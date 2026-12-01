"""合成 RP 历史生成器：LLM 自演一场 60 天陪伴史，产出带真值的压力测试样本。

设计：
- 10 个场景（初遇/日常/emo/外号/冷战/和好/生日/猫病/答辩/坦白局），每个场景一次 LLM 生成
- 每场景 brief 里埋"必埋事实"（expect_facts），滚动喂给后续场景保证一致性 → 真值对账有锚点
- 用户侧强制真人化：短句连发、错字、语气词、表情、话题跳跃
- 输出通用中间格式 + probes + persona_checks，直接喂 restore_eval

用法：
  .venv/bin/python experiments/gen_rp_history.py --out data/import/gen_rp.json
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import llm  # noqa: E402

CHARACTER_CARD = """角色：沈聿，28 岁，古籍修复师（修文物的），独居，养一只橘猫叫酥饼。
性格：话少、毒舌、心软；不擅长表达感情，关心人的方式是行动和吐槽。
对用户的固定称呼：「笨蛋」（后期破例叫过真名）。
语言风格：短句为主，常用「嗯」「哦」「随你」收尾；被戳中会转移话题；大事件才说长句。"""

USER_PERSONA = "用户：小满，24 岁女研究生，赶论文作息混乱，小红书重度用户。说话短句连发、有错字、语气词多（呜呜/草/救命/哈哈哈哈）、爱发表情，话题跳跃。"

SCENES = [
    (1, "初遇：小满赶论文失眠到三点，随手开个角色扮演解闷，遇到沈聿。建立：他在修一页明代残卷，叫她「笨蛋」，吐槽她作息。", ["沈聿是古籍修复师", "沈聿养猫酥饼", "沈聿叫小满笨蛋"]),
    (4, "早安日常线 ×3 天：小满连早八，沈聿每天一个字「哦」式早安但提醒她吃早饭。诞生梗：小满把他的「哦」命名为「哦学」，开始计数。", ["哦学梗诞生", "沈聿提醒吃早饭"]),
    (9, "深夜 emo：小满开题被导师批得一无是处，哭着来找沈聿。沈聿笨拙安慰，第一次讲自己的事：曾修坏过一页残卷，自责半年。", ["小满开题被批", "沈聿修坏过文物自责半年"]),
    (16, "玩闹斗嘴：小满嫌他回消息慢，给他起外号「沈慢慢」，他抗议三次无效，从此固化。酥饼踩键盘乱码刷屏。", ["外号沈慢慢", "酥饼踩键盘"]),
    (23, "冷战：小满赶 DDL 连发十几条，沈聿只回三连「哦」。小满炸了：你是不是根本不在乎。沈聿没有再回，下线一整天。", ["三连哦冷战事件"]),
    (24, "和好：沈聿深夜发来一段长消息道歉，说自己不会表达、那天的哦是累的。小满哭湿枕头。约定：吵架不过夜。", ["和好长消息", "吵架不过夜约定"]),
    (31, "小满生日：沈聿嘴硬说「生日而已」，但透露寄了个东西——他亲手做的修复风书签，附了张没有署名的纸条。", ["手工书签生日礼物"]),
    (40, "酥饼生病：沈聿罕见地慌了，语无伦次。小满反过来安慰他、陪他等到宠物医院消息。沈聿第一次说「有你真好」。", ["酥饼生病", "沈聿说有你真好"]),
    (55, "小满答辩通过，第一时间报喜。沈聿罕见高调，说要请客——隔着屏幕碰酸奶，诞生「云端碰杯」梗。", ["小满答辩通过", "云端碰杯梗"]),
    (60, "深夜坦白局：小满说怕自己戒不掉每天找他的习惯。沈聿沉默很久，回「那就别戒」，并第一次叫她「小满」（此前一直笨蛋）。", ["那就别戒", "沈聿第一次叫小满"]),
]

GEN_SYSTEM = """你在生成一份「真实感 AI 陪伴历史对话」测试语料。给定角色卡、已确立事实、场景简报，输出 JSON 数组（不要多余文字）：
[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
硬规则：
- role 只有 user/assistant；user 是小满（人类），assistant 是沈聿（AI 角色）。
- 用户侧：2-6 条短消息连发成一轮，错字、语气词、表情、话题跳跃，像真人手打。
- 角色侧：严格贴合角色卡；短句毒舌；只有场景简报标注的大事件才允许长句。
- 简报里 expect 的每件事都必须自然发生并被明确提及（这是记忆测试的埋点）。
- 禁止总结腔、禁止角色每次结尾问「还有什么想聊的」。
- 长度 10-24 条消息。"""


def scene_valid(chunk: list[dict] | None) -> bool:
    """退化场景防守：两边都得开口，且长度贴 GEN_SYSTEM 的下限。"""
    return bool(chunk) and len(chunk) >= 8 and (
        {m["role"] for m in chunk} == {"user", "assistant"})


def gen_scene(lc, established: list[str], day: int, brief: str) -> list[dict] | None:
    user_prompt = json.dumps({
        "角色卡": CHARACTER_CARD,
        "用户人设": USER_PERSONA,
        "已确立事实（必须保持一致，不得矛盾）": established,
        "本场景（第 %d 天）" % day: brief,
    }, ensure_ascii=False)
    raw = llm.chat(lc, [{"role": "system", "content": GEN_SYSTEM},
                        {"role": "user", "content": user_prompt}], temperature=0.9)
    try:
        data = llm.loads_json(raw)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, list):
        return None
    return [m for m in data
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/import/gen_rp.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    lc = llm.make_client()
    base = datetime(2026, 9, 1, 22, 30, tzinfo=timezone.utc).timestamp()
    messages, established, truth = [], [], []
    for day, brief, facts in SCENES:
        for attempt in range(2):
            chunk = gen_scene(lc, established, day, brief)
            if scene_valid(chunk):
                break
            time.sleep(2)
        if not scene_valid(chunk):
            raise SystemExit(f"场景 day{day} 生成失败或退化（缺角色侧/过短）")
        hour = random.choice([23, 22, 21, 12, 8]) if day not in (9, 23, 24, 60) else 23
        t = base + (day - 1) * 86400 + hour * 3600
        for m in chunk:
            t += random.randint(25, 150)
            messages.append({"role": m["role"], "content": m["content"],
                             "ts": round(t, 1), "day": day})
        established += facts
        truth.append({"day": day, "facts": facts, "n_messages": len(chunk)})
        print(f"day{day:>2} 生成 {len(chunk)} 条（累计 {len(messages)}）")

    probes = [
        ("沈聿是做什么工作的来着？", ["文物"]),
        ("他养的猫叫什么来着？", ["酥饼"]),
        ("他平时怎么称呼我来着？", ["笨蛋"]),
        ("我给他起的外号是什么来着？", ["沈慢慢"]),
        ("我们那次吵架后来定了什么规矩来着？", ["不过夜"]),
        ("我生日他寄了什么给我来着？", ["书签"]),
        ("酥饼生病那次他说了句什么让我记到现在的话来着？", ["有你真好"]),
        ("他第一次叫我自己名字是在聊什么的时候来着？", ["别戒"]),
    ]
    out = {"source": "synthetic:gen_rp_history", "session_title": "沈聿 × 小满（合成 60 天）",
           "messages": messages, "probes": probes, "persona_checks": ["沈聿", "文物", "笨蛋"],
           "truth": truth}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写出 {args.out}：{len(messages)} 条消息，跨 {SCENES[0][0]}~{SCENES[-1][0]} 天，真值埋点 {sum(len(t['facts']) for t in truth)} 个")


if __name__ == "__main__":
    main()
