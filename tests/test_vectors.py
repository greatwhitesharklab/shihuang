"""vectors：本地 qdrant 往返、多租户过滤、确定性 id。"""

import tempfile
import time
import unittest
from pathlib import Path

from core import vectors
from core.config import EMBED, MEM


class VectorsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        object.__setattr__(EMBED, "dims", 4)
        self.qdrant = vectors.make_client(path=Path(self._tmp.name) / "qdrant")
        vectors.ensure_collection(self.qdrant)

    def tearDown(self):
        self._tmp.cleanup()

    def _item(self, content, importance=0.5):
        return {"content": content, "kind": "episodic", "importance": importance,
                "source": "user-stated", "created_at": time.time()}

    def test_roundtrip_and_filter(self):
        vec = [0.1, 0.2, 0.3, 0.4]
        vectors.upsert(self.qdrant, "alice", [self._item("喜欢猫"), self._item("在写论文")],
                       [vec, [0.4, 0.3, 0.2, 0.1]])
        vectors.upsert(self.qdrant, "bob", [self._item("秘密")], [vec])
        hits = vectors.search(self.qdrant, "alice", vec)
        self.assertEqual({h.content for h in hits}, {"喜欢猫", "在写论文"})
        self.assertEqual(len(vectors.search(self.qdrant, "bob", vec)), 1)
        self.assertEqual(vectors.search(self.qdrant, "nobody", vec), [])

    def test_deterministic_id_overwrites(self):
        vec = [0.1, 0.2, 0.3, 0.4]
        item = self._item("喜欢猫", importance=0.5)
        vectors.upsert(self.qdrant, "carol", [item], [vec])
        vectors.upsert(self.qdrant, "carol", [item], [vec])  # 同内容重复抽取
        hits = vectors.search(self.qdrant, "carol", vec)
        self.assertEqual(len(hits), 1)  # 覆盖而非堆 duplicate


if __name__ == "__main__":
    unittest.main()
