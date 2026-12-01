"""llm：JSON 宽松解析与 extract 校验重试（假 client，不发真实请求）。"""

import json
import unittest

from core.llm import (EXTRACT_SYSTEM, Extraction, Fact, chat_stream, extract,
                      extract_with_moments, loads_json)


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class FakeCompletions:
    def __init__(self, contents):
        self._contents = list(contents)
        self.prompts = []

    def create(self, **kw):
        self.prompts.append(kw)
        return _Resp(self._contents.pop(0))


class FakeClient:
    """client.chat.completions.create 的最小假实现。"""

    def __init__(self, contents):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(contents)


VALID = json.dumps({
    "facts": [{"content": "用户养了一只猫", "kind": "episodic",
               "importance": 0.7, "source": "user-stated"}],
    "user_emotion": "sad", "intensity": 4, "need": "倾诉",
    "relationship_updates": {"intimacy_delta": 1},
}, ensure_ascii=False)


class LoadsJsonTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(loads_json('{"a": 1}'), {"a": 1})

    def test_fenced(self):
        self.assertEqual(loads_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_with_prose(self):
        self.assertEqual(loads_json('好的，结果如下：{"a": 1} 祝好'), {"a": 1})

    def test_array(self):
        self.assertEqual(loads_json('[{"a": 1}, {"b": 2}]'), [{"a": 1}, {"b": 2}])

    def test_fenced_array(self):
        self.assertEqual(loads_json('```json\n[1, 2]\n```'), [1, 2])

    def test_no_json(self):
        with self.assertRaises(ValueError):
            loads_json("没有 json")


class ExtractTest(unittest.TestCase):
    def test_valid_first_try(self):
        out = extract(FakeClient([VALID]), [{"role": "user", "content": "我养了只猫"}])
        self.assertIsInstance(out, Extraction)
        self.assertEqual(out.facts[0].content, "用户养了一只猫")
        self.assertEqual(out.user_emotion, "sad")
        self.assertEqual(out.need, "倾诉")

    def test_retry_after_bad_json(self):
        client = FakeClient(["我想想……", VALID])
        out = extract(client, [{"role": "user", "content": "x"}])
        self.assertEqual(len(out.facts), 1)
        self.assertEqual(len(client.chat.completions.prompts), 2)
        # 重试时错误被喂回
        retry_user = client.chat.completions.prompts[1]["messages"][-1]["content"]
        self.assertIn("不符合 schema", retry_user)

    def test_invalid_field_raises(self):
        bad = json.dumps({"facts": [{"content": "x", "kind": "episodic",
                                     "importance": 5.0}]}, ensure_ascii=False)
        with self.assertRaises(RuntimeError):
            extract(FakeClient([bad, bad]), [], max_retries=1)


class MomentKindTest(unittest.TestCase):
    def test_fact_accepts_moment(self):
        f = Fact(content='酥饼手术等消息时，沈聿对用户说："有你真好。"', kind="moment",
                 importance=0.9)
        self.assertEqual(f.kind, "moment")

    def test_prompt_has_quote_discipline(self):
        # 抽取纪律必须点名 moment 类并要求保留原话（本测试只查 prompt 文本，零 API）
        self.assertIn("moment", EXTRACT_SYSTEM)
        self.assertIn("一字不改", EXTRACT_SYSTEM)
        self.assertIn("原话", EXTRACT_SYSTEM)
        self.assertIn("里程碑", EXTRACT_SYSTEM)  # 多候选时角色里程碑优先于斗嘴梗


class ExtractWithMomentsTest(unittest.TestCase):
    def _main(self, intensity):
        return json.dumps({
            "facts": [{"content": "用户今天答辩", "kind": "episodic", "importance": 0.7}],
            "user_emotion": "sad", "intensity": intensity, "need": "倾诉",
            "relationship_updates": {"intimacy_delta": 1},
        }, ensure_ascii=False)

    def test_low_intensity_single_call(self):
        client = FakeClient([self._main(2)])
        out = extract_with_moments(client, [{"role": "user", "content": "x"}])
        self.assertEqual(out.intensity, 2)
        self.assertEqual(len(client.chat.completions.prompts), 1)  # 强度不够不触发第二遍

    def test_high_intensity_sweeps_and_merges(self):
        sweep = json.dumps({"facts": [{"content": "猫住院那晚他说：\"有你真好。\"",
                                       "importance": 0.9, "source": "quote"}]},
                           ensure_ascii=False)
        client = FakeClient([self._main(4), sweep])
        out = extract_with_moments(client, [{"role": "user", "content": "x"}])
        self.assertIn("moment", {f.kind for f in out.facts})  # 专项结果强制 moment 类
        self.assertEqual(len(client.chat.completions.prompts), 2)

    def test_sweep_failure_degrades(self):
        client = FakeClient([self._main(4), "不是json", "还不是json", "仍不是json"])
        out = extract_with_moments(client, [{"role": "user", "content": "x"}])
        self.assertEqual([f.kind for f in out.facts], ["episodic"])  # 专项挂了不挡主链路
        self.assertEqual(len(client.chat.completions.prompts), 4)    # 主 1 次 + 专项重试耗尽

    def test_dedup_between_passes(self):
        dup = json.dumps({"facts": [{"content": "用户今天答辩", "importance": 0.9,
                                     "source": "quote"}]}, ensure_ascii=False)
        client = FakeClient([self._main(4), dup])
        out = extract_with_moments(client, [{"role": "user", "content": "x"}])
        self.assertEqual(len(out.facts), 1)  # 两遍抽到同一句不重复入库


class ChatStreamTest(unittest.TestCase):
    def test_yields_deltas_in_order(self):
        pieces = ["好", "呀", "，", "小满", "。"]
        chunks = [type("K", (), {"choices": [type("C", (), {
            "delta": type("D", (), {"content": p})()})()]})() for p in pieces]
        client = FakeClient([])
        client.chat.completions.create = lambda **kw: iter(chunks)
        out = "".join(chat_stream(client, [{"role": "user", "content": "x"}]))
        self.assertEqual(out, "好呀，小满。")

    def test_skips_empty_deltas(self):
        chunks = [type("K", (), {"choices": [type("C", (), {
            "delta": type("D", (), {"content": None})()})()]})(),
                  type("K", (), {"choices": [type("C", (), {
            "delta": type("D", (), {"content": "嗯"})()})()]})()]
        client = FakeClient([])
        client.chat.completions.create = lambda **kw: iter(chunks)
        out = "".join(chat_stream(client, []))
        self.assertEqual(out, "嗯")


if __name__ == "__main__":
    unittest.main()
