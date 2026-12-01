"""memory：重排、关系状态 EMA、写入链（假 embed client + 本地 qdrant）。"""

import json
import tempfile
import time
import unittest
from pathlib import Path

from core import memory
from core.config import EMBED, MEM
from core.llm import Extraction, Fact, RelationshipUpdates
from core.vectors import MemoryHit


def _patch_paths(tmp: Path):
    """frozen dataclass 的路径字段替换为测试临时目录。"""
    object.__setattr__(MEM, "users_dir", tmp / "users")
    object.__setattr__(EMBED, "dims", 4)


def _hit(content, score=0.8, importance=0.5, created_at=None):
    return MemoryHit(id=content, content=content, kind="episodic",
                     importance=importance, source="", 
                     created_at=created_at or time.time(),
                     last_hit=created_at or time.time(), score=score)


class RerankTest(unittest.TestCase):
    def test_importance_wins_on_equal_vector(self):
        now = time.time()
        ranked = memory.rerank([_hit("低", importance=0.2),
                                _hit("高", importance=0.9)], now=now)
        self.assertEqual(ranked[0].content, "高")

    def test_recency_boost(self):
        now = time.time()
        ranked = memory.rerank([_hit("旧事", score=0.8, created_at=now - 30 * 86400),
                                _hit("新事", score=0.65, created_at=now)], now=now)
        # 新事：0.6*0.65+0.25*x+0.15*1；旧事：0.6*0.8+0.25*x+0.15*~0.05
        # 新事 ≈ 0.39+0.15 = 0.54+ ，旧事 ≈ 0.48+
        self.assertEqual(ranked[0].content, "新事")

    def test_top_k_limit(self):
        now = time.time()
        hits = [_hit(f"m{i}", score=0.5, importance=0.5) for i in range(12)]
        self.assertLessEqual(len(memory.rerank(hits, now=now)), MEM.recall_top_k)


class FakeEmbedClient:
    """client.embeddings.create 的最小假实现。"""

    def __init__(self, dims=4):
        self.dims = dims

    class _Data:
        embedding = [0.1, 0.2, 0.3, 0.4]

    class embeddings:
        @staticmethod
        def create(**kw):
            texts = kw["input"]
            return type("R", (), {"data": [FakeEmbedClient._Data() for _ in texts]})()


class RelationshipTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        _patch_paths(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _extraction(self, delta=1, add=None, close=None, joke=None):
        return Extraction(facts=[], user_emotion="sad", intensity=4, need="倾诉",
                          relationship_updates=RelationshipUpdates(
                              intimacy_delta=delta, open_thread_add=add,
                              open_thread_close=close, inside_joke=joke))

    def test_ema_moves_slowly(self):
        rel = memory.update_relationship("u1", self._extraction(delta=2))
        self.assertEqual(rel["intimacy"], 30.3)  # 30 + 0.15*2
        self.assertEqual(rel["last_mood"]["emotion"], "sad")

    def test_threads_and_jokes(self):
        memory.update_relationship("u2", self._extraction(add="换导师的事"))
        memory.update_relationship("u2", self._extraction(joke="奶茶自由"))
        memory.update_relationship("u2", self._extraction(close="换导师的事"))
        rel = memory.load_relationship("u2")
        self.assertEqual(rel["open_threads"], [])
        self.assertEqual(rel["inside_jokes"], ["奶茶自由"])

    def test_moments_dedup(self):
        ext = Extraction(facts=[
            Fact(content="有你真好", kind="moment", importance=0.9),
            Fact(content="有你真好", kind="moment", importance=0.9)])
        rel = memory.update_relationship("u2m", ext)
        self.assertEqual(rel["moments"], ["有你真好"])  # 跨轮/同轮重复都只记一次

    def test_moments_cap_drops_oldest(self):
        ext = Extraction(facts=[
            Fact(content=f"金句{i}", kind="moment", importance=0.9)
            for i in range(MEM.max_moments + 2)])
        rel = memory.update_relationship("u2c", ext)
        self.assertEqual(len(rel["moments"]), MEM.max_moments)
        self.assertEqual(rel["moments"][0], "金句2")  # 超限丢最旧

    def test_no_moments_key_when_absent(self):
        rel = memory.update_relationship("u2n", self._extraction(delta=1))
        self.assertNotIn("moments", rel)  # 没有 moment 不往 JSON 里塞空键


class RememberTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        _patch_paths(Path(self._tmp.name))
        from core import vectors
        self.vectors = vectors
        self.qdrant = vectors.make_client(path=Path(self._tmp.name) / "qdrant")
        vectors.ensure_collection(self.qdrant)

    def tearDown(self):
        self._tmp.cleanup()

    def test_profile_facts_skipped(self):
        ext = Extraction(facts=[
            Fact(content="用户叫阿顾", kind="profile", importance=0.9),
            Fact(content="用户今天答辩", kind="episodic", importance=0.8),
        ])
        n = memory.remember(FakeEmbedClient(), self.qdrant, "u3", ext)
        self.assertEqual(n, 1)  # profile 不入向量库

    def test_written_memory_is_recallable(self):
        ext = Extraction(facts=[Fact(content="用户今天答辩", kind="episodic", importance=0.8)])
        memory.remember(FakeEmbedClient(), self.qdrant, "u4", ext)
        hits = self.vectors.search(self.qdrant, "u4", [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].content, "用户今天答辩")

    def test_user_isolation(self):
        ext = Extraction(facts=[Fact(content="秘密", kind="episodic", importance=0.5)])
        memory.remember(FakeEmbedClient(), self.qdrant, "u5", ext)
        self.assertEqual(len(self.vectors.search(self.qdrant, "other", [0.1, 0.2, 0.3, 0.4])), 0)

    def test_profile_json_roundtrip(self):
        memory.save_profile("u6", {"name": "阿顾", "stable_facts": ["爱猫"]})
        self.assertEqual(memory.load_profile("u6")["stable_facts"], ["爱猫"])
        self.assertEqual(memory.load_profile("nobody"), memory.DEFAULT_PROFILE)
        # 上面 load_profile 会创建目录，属预期副作用
        self.assertTrue(json.loads(json.dumps(memory.DEFAULT_PROFILE)) == memory.DEFAULT_PROFILE)


if __name__ == "__main__":
    unittest.main()
