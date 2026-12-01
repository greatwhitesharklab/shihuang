"""导入器：官方 JSON fragment 过滤 + 旧版 CSV 解析（合成样本，无 API 消耗）。"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from core.import_deepseek import (iter_official_sessions, parse_old_csv,
                                  parse_share_payload)


def _write_session(path: Path, messages):
    path.write_text(json.dumps({
        "id": "s1", "title": "测试会话", "inserted_at": "2026-11-01T10:00:00Z",
        "messages": messages,
    }, ensure_ascii=False), encoding="utf-8")


def _msg(role, iso, frags):
    return {"role": role, "inserted_at": iso, "fragments":
            [{"type": t, "content": c} for t, c in frags]}


class OfficialParseTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        _write_session(self.dir / "s1.json", [
            _msg("USER", "2026-11-01T10:01:00Z",
                 [("REQUEST", "我爸住院了"), ("THINK", "用户情绪低落")]),
            _msg("ASSISTANT", "2026-11-01T10:01:30Z",
                 [("THINK", "推理内容"), ("RESPONSE", "嗯，我在。"), ("TOOL_SEARCH", "搜索结果")]),
            # 非法元素与空 fragments
            ["not", "a", "dict"],
            {"role": "USER", "inserted_at": "2026-11-01T10:02:00Z", "fragments": []},
        ])

    def tearDown(self):
        self._tmp.cleanup()

    def test_noise_filtered_and_roles_mapped(self):
        sessions = list(iter_official_sessions(self.dir))
        self.assertEqual(len(sessions), 1)
        msgs = sessions[0]["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[0]["content"], "我爸住院了")  # THINK 已滤
        self.assertEqual(msgs[1]["content"], "嗯，我在。")  # TOOL_SEARCH 已滤
        from datetime import datetime, timezone
        expected = datetime(2026, 11, 1, 10, 1, tzinfo=timezone.utc).timestamp()
        self.assertEqual(msgs[0]["ts"], expected)  # ISO 时间戳转 epoch


class OldCsvTest(unittest.TestCase):
    def test_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chat.csv"
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "time", "role", "content"])
                w.writerow([1, "2024-09-10 09:37:39.493803", "assistant", "你好呀"])
                w.writerow([2, "2024-09-10 09:38:00", "user", "嗨"])
                w.writerow([3, "2024-09-10 09:39:00", "system", "应过滤"])
            msgs = parse_old_csv(p)
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0]["role"], "assistant")
            self.assertIsNotNone(msgs[0]["ts"])


class SharePayloadTest(unittest.TestCase):
    def test_parse_share(self):
        payload = {"data": {"biz_code": 0, "biz_data": {
            "title": "Shared Conversation",
            "messages": [
                {"message_id": 1, "role": "USER", "inserted_at": 1795664021.4,
                 "fragments": [{"type": "REQUEST", "content": "过桥要多久"}]},
                {"message_id": 2, "role": "ASSISTANT", "inserted_at": 1795664080.0,
                 "fragments": [{"type": "THINK", "content": "推理"},
                               {"type": "RESPONSE", "content": "约 20 分钟"}]},
                {"message_id": 3, "role": "ASSISTANT", "inserted_at": 1795664090.0,
                 "fragments": [{"type": "TOOL_SEARCH", "content": "噪声"}]},
            ]}}}
        out = parse_share_payload(payload)
        self.assertIsNotNone(out)
        self.assertEqual(len(out["messages"]), 2)  # TOOL_SEARCH 噪声会话被丢
        self.assertEqual(out["messages"][0]["content"], "过桥要多久")
        self.assertEqual(out["messages"][1]["ts"], 1795664080.0)  # epoch 直通

    def test_parse_share_empty(self):
        self.assertIsNone(parse_share_payload({"data": {"biz_data": {"messages": []}}}))


if __name__ == "__main__":
    unittest.main()
