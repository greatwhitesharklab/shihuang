"""session 层集成：假 client 走完一轮（主回复 + 写入链）。"""

import json
import tempfile
import unittest
from pathlib import Path

from core.config import MEM
from core.session import ChatSession


class _Msg:
    def __init__(self, content):
        self.content = content


class _Resp:
    def __init__(self, content):
        self.choices = [type("C", (), {"message": _Msg(content)})()]


class _Chunk:
    """流式增量：content 拆成逐字 delta。"""

    def __init__(self, content):
        self.choices = [type("C", (), {"delta": type("D", (), {"content": content})()})()]


class FakeCompletions:
    def __init__(self, contents):
        self._contents = list(contents)
        self.prompts = []

    def create(self, **kw):
        self.prompts.append(kw)
        if kw.get("stream"):
            return iter(_Chunk(ch) for ch in self._contents.pop(0))
        return _Resp(self._contents.pop(0))


class FakeLlmClient:
    def __init__(self, contents):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(contents)


class FakeEmbedClient:
    class _Data:
        embedding = [0.1, 0.2, 0.3, 0.4]

    class embeddings:
        @staticmethod
        def create(**kw):
            return type("R", (), {"data": [FakeEmbedClient._Data() for _ in kw["input"]]})()


REPLY = "好呀，我记住了。"
EXTRACT = json.dumps({
    "facts": [{"content": "用户养了一只猫", "kind": "episodic",
               "importance": 0.6, "source": "user-stated"}],
    "user_emotion": "happy", "intensity": 3, "need": "陪伴",
    "relationship_updates": {"intimacy_delta": 1},
}, ensure_ascii=False)
CARD = json.dumps({"name": "阿灰", "persona_card": "你是阿灰，用户养的猫成精，每句以喵结尾。"},
                  ensure_ascii=False)


class SessionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        object.__setattr__(MEM, "users_dir", Path(self._tmp.name) / "users")
        object.__setattr__(MEM, "qdrant_path", Path(self._tmp.name) / "qdrant")
        from core import vectors
        self.vectors = vectors
        self.session = ChatSession("sess-u", llm_client=FakeLlmClient([REPLY, EXTRACT]),
                                   embed_client=FakeEmbedClient(),
                                   qdrant=vectors.make_client(path=Path(self._tmp.name) / "qdrant"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_handle_full_round(self):
        reply = self.session.handle("我养了一只猫！")
        self.assertEqual(reply, REPLY)
        # 原文近窗入 history
        self.assertEqual(len(self.session.history), 2)
        # 写入链：情景记忆已落库
        hits = self.vectors.search(self.session.qdrant, "sess-u", [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(len(hits), 1)
        self.assertIn("猫", hits[0].content)
        # 关系状态有标注
        from core import memory
        rel = memory.load_relationship("sess-u")
        self.assertEqual(rel["last_mood"]["emotion"], "happy")
        # 30 + 0.15*1，round(…,1) 后为 30.1（银行家舍入）
        self.assertAlmostEqual(rel["intimacy"], 30.1, places=2)

    def test_write_failure_does_not_block_reply(self):
        # 抽取输出坏 JSON → 写入链失败，但回复照常返回
        self.session.llm_client = FakeLlmClient([REPLY, "不是json"])
        reply = self.session.handle("在吗")
        self.assertEqual(reply, REPLY)

    def test_stream_round_writes_memory(self):
        # 流式：delta 拼出全文，done 收尾，写入链照常生效
        events = list(self.session.stream("我养了一只猫！"))
        deltas = [e for e in events if e["type"] == "delta"]
        self.assertEqual("".join(d["t"] for d in deltas), REPLY)
        self.assertEqual(events[-1]["type"], "done")
        hits = self.vectors.search(self.session.qdrant, "sess-u", [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(len(hits), 1)
        self.assertIn("猫", hits[0].content)

    def test_stream_llm_error_emits_error_event(self):
        # 主回复中途挂 → error 事件，不吐 done，也不写入
        self.session.llm_client = FakeLlmClient([])
        self.session.llm_client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(
            RuntimeError("网关断了"))
        events = list(self.session.stream("在吗"))
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(len(self.session.history), 0)  # 没攒到回复就不落 history


class ConsolidateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        object.__setattr__(MEM, "users_dir", Path(self._tmp.name) / "users")
        object.__setattr__(MEM, "qdrant_path", Path(self._tmp.name) / "qdrant")
        object.__setattr__(MEM, "consolidate_every_turns", 3)  # 缩短周期便于测试
        from core import vectors
        self.vectors = vectors
        self.qdrant = vectors.make_client(path=Path(self._tmp.name) / "qdrant")

    def tearDown(self):
        self._tmp.cleanup()

    def test_first_turn_grows_card_then_periodic(self):
        # 无卡：首轮后立即巩固长出卡；随后每 3 轮一次
        s = ChatSession("cons-u", llm_client=FakeLlmClient(
            [REPLY, EXTRACT, CARD,                      # 第1轮：回复+抽取+巩固
             REPLY, EXTRACT,                            # 第2轮：无巩固（1%3≠0）
             REPLY, EXTRACT, CARD,                      # 第3轮：巩固
             REPLY, EXTRACT]),                          # 第4轮：无巩固
            embed_client=FakeEmbedClient(), qdrant=self.qdrant)
        for i in range(4):
            s.handle(f"第{i}句")
        prompts = s.llm_client.chat.completions.prompts
        consolidate_calls = [p for p in prompts
                             if "角色设定维护器" in p["messages"][0]["content"]]
        self.assertEqual(len(consolidate_calls), 2)
        from core import memory
        self.assertEqual(memory.load_profile("cons-u")["persona_name"], "阿灰")

    def test_consolidation_failure_does_not_block(self):
        # 巩固输出坏 JSON → 不挡聊天，卡保持为空
        s = ChatSession("cons-u2", llm_client=FakeLlmClient(
            [REPLY, EXTRACT, "不是json", REPLY, EXTRACT]),
            embed_client=FakeEmbedClient(), qdrant=self.qdrant)
        r1 = s.handle("在吗")
        self.assertEqual(r1, REPLY)
        r2 = s.handle("又一句")  # 第2轮无巩固（失败后仍无卡→第2轮本就有1%3≠0跳过）
        self.assertEqual(r2, REPLY)
        from core import memory
        self.assertEqual(memory.load_profile("cons-u2").get("persona_card") or "", "")


if __name__ == "__main__":
    unittest.main()
