"""restore 管线：分块 + 全流程（假客户端，零 API）。"""

import json
import tempfile
import unittest
from pathlib import Path

from core.config import EMBED, MEM
from core.restore import chunk_history, run_restore

EXTRACT = json.dumps({
    "facts": [{"content": "用户叫小满", "kind": "profile", "importance": 0.9, "source": "x"},
              {"content": "用户今天在赶论文", "kind": "episodic", "importance": 0.6, "source": "x"}],
    "user_emotion": "calm", "intensity": 2, "need": "陪伴",
    "relationship_updates": {"intimacy_delta": 0},
}, ensure_ascii=False)
MERGED = {"name": "小满", "stable_facts": ["是研究生"]}
CARD = json.dumps({"name": "沈聿", "persona_card": "你是沈聿，修文物的。",
                   "style_traits": ["话少"]}, ensure_ascii=False)


class _Msg:
    def __init__(self, c):
        self.content = c


class FakeCompletions:
    def __init__(self, contents):
        self._c = list(contents)
        self.prompts = []

    def create(self, **kw):
        self.prompts.append(kw)
        return type("R", (), {"choices": [type("C", (), {"message": _Msg(self._c.pop(0))})()]})()


class FakeLlm:
    def __init__(self, contents):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(contents)


class FakeEmbed:
    class _D:
        embedding = [0.1, 0.1, 0.1, 0.1]

    class embeddings:
        @staticmethod
        def create(**kw):
            return type("R", (), {"data": [FakeEmbed._D() for _ in kw["input"]]})()


class ChunkTest(unittest.TestCase):
    def test_chunks_window_stride(self):
        msgs = [{"role": "user", "content": str(i)} for i in range(10)]
        chunks = chunk_history(msgs, window=6, stride=4)
        self.assertEqual([len(c) for c in chunks], [6, 6, 2])  # 起点 0/4/8

    def test_short_history(self):
        self.assertEqual(len(chunk_history([])), 0)
        self.assertEqual(len(chunk_history([{"role": "user", "content": "hi"}])), 1)


class RunRestoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        object.__setattr__(MEM, "users_dir", Path(self._tmp.name) / "users")
        object.__setattr__(MEM, "qdrant_path", Path(self._tmp.name) / "qdrant")
        import unittest.mock as m
        # 2 块抽取 + 2 次画像合并 + 1 次人格卡 = 5 个响应
        self.llm = FakeLlm([EXTRACT, EXTRACT, json.dumps(MERGED), json.dumps(MERGED), CARD])
        self.embed = FakeEmbed()
        self.patchers = [
            m.patch("core.restore.llm.make_client", return_value=self.llm),
            m.patch("core.restore.embed.make_client", return_value=self.embed),
        ]
        for p in self.patchers:
            p.start()
        from core import vectors
        self.qdrant = vectors.make_client(path=Path(self._tmp.name) / "qdrant")
        self.vectors = vectors

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self._tmp.cleanup()

    def test_full_pipeline_writes_memory_and_card(self):
        msgs = [{"role": "user", "content": f"消息{i}",
                 "ts": 1700000000 + i * 60} for i in range(8)]
        progress = []
        out = run_restore(self.qdrant, "rst-u", msgs,
                          llm_cfg=None, embed_cfg=None,  # make_client 已 mock，配置不参与
                          progress=lambda d, t: progress.append((d, t)))
        # 8 条消息 → 起点 range(0,7,4)=[0,4] → 2 块
        self.assertEqual(out["n_chunks"], 2)
        self.assertEqual(out["skipped"], 0)
        self.assertEqual(out["persona_name"], "沈聿")
        self.assertIn("修文物", out["persona_card"])
        self.assertGreater(out["n_memories"], 0)
        hits = self.vectors.search(self.qdrant, "rst-u", [0.1, 0.1, 0.1, 0.1])
        self.assertTrue(any("赶论文" in h.content for h in hits))  # episodic 入向量库
        from core import memory
        self.assertEqual(memory.load_profile("rst-u")["name"], "小满")
        self.assertEqual(progress[-1], (2, 2))


if __name__ == "__main__":
    unittest.main()
