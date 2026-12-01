"""persona：模式映射与 system prompt 渲染。"""

import unittest

from core import persona
from core.vectors import MemoryHit


class SelectModeTest(unittest.TestCase):
    def test_default_daily(self):
        self.assertEqual(persona.select_mode(None, None), "daily")

    def test_mapping(self):
        self.assertEqual(persona.select_mode("sad", "倾诉"), "listen")
        self.assertEqual(persona.select_mode("angry", "倾诉"), "listen")
        self.assertEqual(persona.select_mode("sad", "陪伴"), "comfort")
        self.assertEqual(persona.select_mode("happy", "玩闹"), "playful")
        self.assertEqual(persona.select_mode("calm", "建议"), "advise")
        self.assertEqual(persona.select_mode("calm", "陪伴"), "daily")

    def test_unknown_falls_back(self):
        self.assertEqual(persona.select_mode("surprised", "瞎逛"), "daily")


class RenderSystemTest(unittest.TestCase):
    def _hit(self, content):
        return MemoryHit(id="x", content=content, kind="episodic", importance=0.7,
                         source="user-stated", created_at=1.0, last_hit=1.0, score=0.9)

    def test_contains_sections(self):
        profile = {"name": "阿顾", "stable_facts": ["在准备硕士论文"]}
        rel = {"intimacy": 32.5, "mood_baseline": "calm",
               "open_threads": ["答辩的修改意见"], "inside_jokes": [],
               "last_mood": {"emotion": "sad", "intensity": 4, "need": "倾诉"}}
        prompt = persona.render_system(profile, rel, [self._hit("答辩被导师批评了")], "comfort")
        for token in ["小猪", "comfort", "阿顾", "硕士论文", "答辩的修改意见",
                      "32.5", "答辩被导师批评了", "sad"]:
            self.assertIn(token, prompt)

    def test_cold_start(self):
        rel = {"intimacy": 30.0, "mood_baseline": "calm", "open_threads": [],
               "inside_jokes": [], "last_mood": None}
        prompt = persona.render_system({}, rel, [], "daily")
        self.assertIn("还不了解用户", prompt)
        self.assertIn("（无）", prompt)

    def test_imported_persona_overrides(self):
        rel = {"intimacy": 30.0, "mood_baseline": "calm", "open_threads": [],
               "inside_jokes": [], "last_mood": None}
        profile = {"persona_card": "你扮演何以琛，C大法学才子，冷淡寡言。"}
        prompt = persona.render_system(profile, rel, [], "daily")
        self.assertIn("何以琛", prompt)
        self.assertNotIn("圆滚滚", prompt)  # 小猪卡被覆盖

    def test_moments_rendered_as_shared_memory(self):
        rel = {"intimacy": 30.0, "mood_baseline": "calm", "open_threads": [],
               "inside_jokes": [], "last_mood": None,
               "moments": ['酥饼手术等消息时，沈聿对用户说："有你真好。"']}
        prompt = persona.render_system({}, rel, [], "daily")
        self.assertIn("共同记忆", prompt)
        self.assertIn("有你真好", prompt)

    def test_no_moments_section_when_absent(self):
        rel = {"intimacy": 30.0, "mood_baseline": "calm", "open_threads": [],
               "inside_jokes": [], "last_mood": None}  # 旧用户 JSON 无 moments 键
        prompt = persona.render_system({}, rel, [], "daily")
        self.assertNotIn("共同记忆", prompt)


if __name__ == "__main__":
    unittest.main()
