"""还原管线（web 后端复用）：历史消息 → 分块抽取 → 三层记忆 → 人格卡。

从 experiments/restore_eval.py 的主流程抽成可复用函数（带进度回调）；
命令行评测脚本保持独立不动。客户端由调用方注入（web 端按用户 BYOK 配置现造）。
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from core import embed, llm, memory, vectors

log = logging.getLogger(__name__)

WINDOW, STRIDE = 6, 4

PERSONA_SYSTEM = """你是角色卡提取器。阅读用户与某个 AI 角色的历史对话，输出严格 JSON（不要多余文字）：
{"name": "角色名或null",
 "persona_card": "以'你是…'开头的角色设定，供模型扮演：身份/性格/说话风格/口头禅/与用户的关系/禁忌。300字以内，只依据对话内容。",
 "style_traits": ["风格特征1", "..."]}
不臆造；对话里看不出的就写 null/省略。"""


def chunk_history(history: list[dict], window: int = WINDOW, stride: int = STRIDE) -> list[list[dict]]:
    if len(history) < 2:
        return [history] if history else []
    return [history[i:i + window] for i in range(0, len(history) - 1, stride)]


def run_restore(qdrant, memory_id: str, messages: list[dict], *,
                llm_cfg, embed_cfg, workers: int = 4,
                progress=None) -> dict:
    """跑完整还原，返回人格卡与统计。llm_cfg/embed_cfg 为 core.config 里的 dataclass。"""
    lc = llm.make_client(llm_cfg)
    ec = embed.make_client(embed_cfg)
    vectors.ensure_collection(qdrant)

    chunks = chunk_history(messages)
    n = len(chunks)

    def _ext(i):
        try:
            return i, llm.extract_with_moments(lc, chunks[i]), None
        except Exception as e:  # 单块失败不挡整体
            log.warning("还原第 %d 块抽取失败：%s", i, e)
            return i, None, str(e)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_ext, range(n)):
            results.append(r)
            if progress:
                progress(len(results), n)

    ok = [(i, ext) for i, ext, _ in sorted(results) if ext is not None]
    skipped = n - len(ok)

    # 按时间序写入（块内消息带 ts 用均值，否则按块序倒推）
    for pos, (i, ext) in enumerate(ok):
        ts_list = [m.get("ts") for m in chunks[i] if m.get("ts")]
        ts = (sum(ts_list) / len(ts_list)) if ts_list else time.time() - (n - i) * 3600
        memory.remember(ec, qdrant, memory_id, ext, now=ts)
        pf = [f for f in ext.facts if f.kind == "profile"]
        if pf:
            memory.merge_profile(lc, memory_id, pf)
        memory.update_relationship(memory_id, ext)

    # 人格卡（全部对话，一次性抽取）
    card = {}
    try:
        raw = llm.chat(lc, [
            {"role": "system", "content": PERSONA_SYSTEM},
            {"role": "user", "content": json.dumps(messages, ensure_ascii=False)},
        ], temperature=0.1)
        card = llm.loads_json(raw)
    except Exception as e:
        log.warning("人格卡抽取失败：%s", e)
    profile = memory.load_profile(memory_id)
    profile["persona_card"] = card.get("persona_card") or ""
    if card.get("name"):
        profile["persona_name"] = card["name"]
    memory.save_profile(memory_id, profile)

    stored = len(vectors.search(qdrant, memory_id,
                                embed.embed_query(ec, "全部"), limit=500))
    return {"persona_name": card.get("name"),
            "persona_card": profile["persona_card"],
            "n_messages": len(messages), "n_chunks": n, "skipped": skipped,
            "n_memories": stored,
            "open_threads": memory.load_relationship(memory_id)["open_threads"]}
