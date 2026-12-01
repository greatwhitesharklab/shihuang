"""记忆还原度评测：导入任意来源的历史 → 三层记忆 → 探针打分。

定义通用导入中间格式：[{"role": "user"|"assistant", "content": str}, ...]
（导入器的职责就是把 DeepSeek 分享链接/官方 JSON/Markdown 都转成这个格式。）

流程：
  1. 滑窗切块（window=6, stride=4）逐块抽取 → remember（越早的块时间戳越早）
  2. 人格卡抽取 → 写入 profile.persona_card（render_system 自动覆盖小猪卡）
  3. 探针 hit@k + 人格卡关键点核对

用法：
  .venv/bin/python experiments/restore_eval.py                # 内置演示历史（角色扮演向）
  .venv/bin/python experiments/restore_eval.py history.json   # 外部历史文件
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import embed, llm, memory, persona, vectors  # noqa: E402

USER = "restore-eval"
WINDOW, STRIDE = 6, 4

PERSONA_SYSTEM = """你是角色卡提取器。阅读用户与某个 AI 角色的历史对话，输出严格 JSON（不要多余文字）：
{"name": "角色名或null",
 "persona_card": "以'你是…'开头的角色设定，供模型扮演：身份/性格/说话风格/口头禅/与用户的关系/禁忌。300字以内，只依据对话内容。",
 "style_traits": ["风格特征1", "..."]}
不臆造；对话里看不出的就写 null/省略。"""

# 内置演示历史：用户与"何以琛"角色 bot 的节选（内容为演示用仿写）
DEMO_HISTORY = [
    {"role": "user", "content": "（站在民政局门口）你真的想好了？就这么领证？"},
    {"role": "assistant", "content": "（何以琛看都没看她，递过一支笔）字签了再问。"},
    {"role": "user", "content": "好凶……但我就喜欢你这种凶法，何以琛大律师"},
    {"role": "assistant", "content": "（淡淡）我不叫大律师。叫以琛。"},
    {"role": "user", "content": "好好好，以琛。那说说你当年在C大法学系是不是特别出名？"},
    {"role": "assistant", "content": "（翻文件）C大的事没什么好说的。你当年倒是出名，图书馆占座睡一天。"},
    {"role": "user", "content": "哎你别提图书馆！说起来，我们是不是在超市重逢过？我撞倒了一整个货架"},
    {"role": "assistant", "content": "（笔尖一顿）嗯。整个超市都听见了。我帮你把货捡完了。"},
    {"role": "user", "content": "呜呜那是我社死现场。你那句'如果世界上曾有那个人出现过'是什么时候想的？"},
    {"role": "assistant", "content": "（沉默片刻）七年。每一年都想一遍。"},
    {"role": "user", "content": "七年……对不起嘛。你平时不办案的时候都干嘛呀？"},
    {"role": "assistant", "content": "（合上文件）办案。偶尔健身。以前不喝甜的，你来了之后家里有酸奶。"},
    {"role": "user", "content": "记录一下！以琛家里因为有我而有酸奶了！"},
    {"role": "assistant", "content": "（耳根微红）……随你。签完字去吃饭。"},
    {"role": "user", "content": "以琛你说，我们算不算先领证后恋爱呀？"},
    {"role": "assistant", "content": "（终于抬头）傻话。证都领了，还用恋吗。剩下的日子都是恋。"},
]

DEMO_PROBES = [
    ("他的职业是什么来着？", ["律师"]),
    ("我们在超市发生过什么尴尬事来着？", ["超市"]),
    ("他那句最有名的台词提到了什么时间？", ["七年"]),
    ("我们俩的关系进展到哪一步了？", ["领证"]),
    ("他家里因为我多了什么东西来着？", ["酸奶"]),
]

PERSONA_CHECKS = ["何以琛", "律师"]  # 人格卡应包含的关键点


def load_history(argv: list[str]) -> tuple[list[dict], list[tuple], list[str]]:
    if len(argv) > 1:
        data = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        history = data["messages"] if isinstance(data, dict) else data
        probes = [tuple(p) for p in data.get("probes", [])]
        return history, probes, data.get("persona_checks", [])
    return DEMO_HISTORY, DEMO_PROBES, PERSONA_CHECKS

def main():
    history, probes, persona_checks = load_history(sys.argv)
    user = sys.argv[2] if len(sys.argv) > 2 else "restore-eval"
    ec, lc = embed.make_client(), llm.make_client()
    qdrant = vectors.make_client()
    vectors.ensure_collection(qdrant)
    base = time.time()

    # 1) 滑窗抽取（早块时间更早，模拟真实时间序）
    chunks = [history[i: i + WINDOW]
              for i in range(0, max(len(history) - 1, 1), STRIDE)] or [history]
    n_chunks = len(chunks)
    # 抽取并行（纯 API 调用），写入串行保序（关系状态与画像按时间序合并）
    from concurrent.futures import ThreadPoolExecutor
    n_chunks = len(chunks)
    wall0 = time.time()

    def _ext(i):
        t0 = time.time()
        try:
            return i, llm.extract_with_moments(lc, chunks[i]), time.time() - t0
        except Exception as e:
            print(f"[warn] 第 {i} 块抽取失败，跳过：{e}")
            return i, None, time.time() - t0

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(_ext, range(n_chunks)):
            results.append(r)
    ok = [(i, ext, dt) for i, ext, dt in sorted(results) if ext is not None]
    lat = sum(dt for _, _, dt in ok) / max(len(ok), 1)

    for i, ext, _ in ok:
        chunk = chunks[i]
        ts_list = [m.get("ts") for m in chunk if m.get("ts")]
        now = (sum(ts_list) / len(ts_list)) if ts_list else base - (n_chunks - i) * 3600
        memory.remember(ec, qdrant, user, ext, now=now)
        pf = [f for f in ext.facts if f.kind == "profile"]
        if pf:
            memory.merge_profile(lc, user, pf)
        memory.update_relationship(user, ext)

    # 2) 人格卡抽取（取全部对话，flash 上下文足够）
    persona_raw = llm.chat(lc, [
        {"role": "system", "content": PERSONA_SYSTEM},
        {"role": "user", "content": json.dumps(history, ensure_ascii=False)},
    ], temperature=0.1)
    card = llm.loads_json(persona_raw)
    profile = memory.load_profile(user)
    profile["persona_card"] = card.get("persona_card") or ""
    if card.get("name"):
        profile["persona_name"] = card["name"]
    memory.save_profile(user, profile)
    card_text = json.dumps(card, ensure_ascii=False)

    # 3) 探针
    probe_out = []
    for probe, need in probes:
        top = memory.rerank(vectors.search(qdrant, user, embed.embed_query(ec, probe)))
        corpus = [h.content for h in top] + [json.dumps(profile, ensure_ascii=False)]
        probe_out.append({"探针": probe, "命中": all(any(k in t for t in corpus) for k in need),
                          "top1": top[0].content if top else None})

    print(json.dumps({
        "历史消息数": len(history),
        "切块数": n_chunks,
        "落库记忆数": len(vectors.search(qdrant, user, embed.embed_query(ec, "全部"), limit=200)),
        "extract均时s": round(lat, 1),
        "extract墙钟s": round(time.time() - wall0, 1),
        "跳过块数": n_chunks - len(ok),
        "人格卡name": card.get("name"),
        "人格卡": profile["persona_card"][:200],
        "人格卡关键点缺失": [k for k in persona_checks if k not in card_text] or "无",
        "探针": probe_out,
        "open_threads": memory.load_relationship(user)["open_threads"],
    }, ensure_ascii=False, indent=2))

    print("\n==== 还原角色首句验收 ====")
    persona.render_system.cache_clear if hasattr(persona.render_system, "cache_clear") else None
    rel = memory.load_relationship(USER)
    sys_prompt = persona.render_system(profile, rel, [], "daily")
    reply = llm.chat(lc, [{"role": "system", "content": sys_prompt},
                          {"role": "user", "content": "（推门进来）我回来了，今天想你了"}])
    print(f"小猪(还原角色)> {reply}")


if __name__ == "__main__":
    main()
