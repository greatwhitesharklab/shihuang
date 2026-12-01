"""会话层：一轮对话的完整链路，CLI 与网页壳共用。

链路：召回(向量+重要度+时间) → persona.render → llm.chat 主回复 → 写入链
(extract → remember → merge_profile → update_relationship)。写入失败不挡回复。
"""

import logging

from core import consolidate, embed, llm, memory, persona, vectors
from core.config import MEM

log = logging.getLogger(__name__)


class ChatSession:
    """一个 (user_id) 的对话会话；history 是原文近窗，跨进程不持久。"""

    def __init__(self, user_id: str, *, llm_client=None, embed_client=None, qdrant=None):
        self.user_id = user_id
        self.llm_client = llm_client or llm.make_client()
        self.embed_client = embed_client or embed.make_client()
        self.qdrant = qdrant or vectors.make_client()
        vectors.ensure_collection(self.qdrant)
        self.history: list[dict[str, str]] = []

    def _prepare(self, text: str) -> list[dict[str, str]]:
        """召回 + 画像/关系加载 + system prompt 组装，handle/stream 共用。"""
        memories = memory.recall(self.embed_client, self.qdrant, self.user_id, text)
        profile = memory.load_profile(self.user_id)
        relationship = memory.load_relationship(self.user_id)
        last = relationship.get("last_mood") or {}
        mode = persona.select_mode(last.get("emotion"), last.get("need"))
        messages = [{"role": "system",
                     "content": persona.render_system(profile, relationship, memories, mode)}]
        messages += self.history[-MEM.recent_turns:]
        messages.append({"role": "user", "content": text})
        return messages

    def _after_reply(self, text: str, reply: str) -> None:
        """回复落 history + 记忆写入链（失败不挡聊天）+ 人格巩固（聊天长设定）。"""
        self.history += [{"role": "user", "content": text},
                         {"role": "assistant", "content": reply}]
        try:
            extraction = llm.extract_with_moments(self.llm_client, self.history[-6:])
            memory.remember(self.embed_client, self.qdrant, self.user_id, extraction)
            profile_facts = [f for f in extraction.facts if f.kind == "profile"]
            if profile_facts:
                memory.merge_profile(self.llm_client, self.user_id, profile_facts)
            memory.update_relationship(self.user_id, extraction)
        except Exception as e:
            log.warning("记忆写入失败 user=%s: %s", self.user_id, e)
        try:
            profile = memory.load_profile(self.user_id)
            turns = len(self.history) // 2
            if consolidate.should_consolidate(profile, turns, MEM.consolidate_every_turns):
                consolidate.consolidate_persona(self.llm_client, self.user_id,
                                                recent_dialog=self.history[-20:],
                                                profile=profile)
        except Exception as e:
            log.warning("人格巩固跳过 user=%s: %s", self.user_id, e)

    def handle(self, text: str) -> str:
        """一轮完整对话，返回整段回复（CLI / 非流式用）。"""
        reply = llm.chat(self.llm_client, self._prepare(text))
        self._after_reply(text, reply)
        return reply

    def stream(self, text: str):
        """流式一轮：逐段 yield {"type":"delta","t":...}，回复攒完后走写入链，再 yield done/error。"""
        parts = []
        try:
            for delta in llm.chat_stream(self.llm_client, self._prepare(text)):
                parts.append(delta)
                yield {"type": "delta", "t": delta}
        except Exception as e:
            yield {"type": "error", "detail": str(e)}
            return
        self._after_reply(text, "".join(parts))
        yield {"type": "done"}
