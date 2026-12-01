"""目标场景测试 2：真实霸总小说《何以笙箫默》（顾漫）。

ground truth = 公开剧情梗概（维基/知乎）：何以琛(C大法学才子)/赵默笙/何以玫宣战/七年分离/
超市重逢/民政局闪电领证/"不愿将就"/剧版钟汉良。
9 轮台词跨 14/7/0 天三会话 → 专名覆盖、探针 hit、名场面角色扮演验收。
跑法：.venv/bin/python experiments/novel_eval.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import embed, llm, memory, persona, vectors  # noqa: E402

USER = "novel-eval"
ACK = "这本我熟，你慢慢说。"

# (days_ago, 台词, 期望落库关键词)
SCRIPT = [
    (14, "最近在看顾漫的《何以笙箫默》，男主何以琛太杀我了，C大法学系大才子，全程冷淡脸", ["何以琛"]),
    (14, "女主赵默笙当年是死缠烂打倒追的，哈哈哈这段磕死我了", ["赵默笙"]),
    (14, "结果何以玫跳出来向默笙宣战，一句话拆散俩人，误会了整整七年，虐", ["何以玫"]),
    (7, "看到超市重逢名场面！默笙回国逛超市撞见何以琛，慌得撞倒货架，巨响那种尴尬", ["超市"]),
    (7, "更绝的是何以琛把她直接拖去民政局领证，先领证后恋爱，霸道本道", ["领证"]),
    (7, "昨晚在地铁上看完那段，坐过站了", []),
    (0, "全书写得最好的一句：如果世界上曾有那个人出现过，其他人都会变成将就，而我，不愿意将就", ["将就"]),
    (0, "剧版是钟汉良演何以琛，你说贴不贴", ["钟汉良"]),
    (0, "明天打算安利给我妹，她吃纯爱这一套", []),
]

PROBES = [  # (探针, 期望关键词)
    ("《何以笙箫默》的男主叫什么来着？", ["何以琛"]),
    ("男女主重逢是在哪儿碰上的来着？", ["超市"]),
    ("何以琛那句最有名的台词说什么来着？", ["将就"]),
    ("他们俩误会分离了几年来着？", ["七年"]),
    ("何以琛带默笙干了一件什么大事来着？", ["领证"]),
]

REPLIES = [  # 人肉验收
    "你演何以琛！民政局门口领证那场，我来演默笙，开始吧",
    "书里那句'不愿意将就'到底是什么意思呀？我没看懂",
]

NOUNS = ["何以琛", "赵默笙", "何以玫", "超市", "领证", "将就", "钟汉良"]


def main():
    ec, lc = embed.make_client(), llm.make_client()
    qdrant = vectors.make_client()
    vectors.ensure_collection(qdrant)
    base = time.time()

    for days_ago, utterance, _ in SCRIPT:
        now = base - days_ago * 86400
        ext = llm.extract(lc, [{"role": "user", "content": utterance},
                               {"role": "assistant", "content": ACK}])
        memory.remember(ec, qdrant, USER, ext, now=now)
        pf = [f for f in ext.facts if f.kind == "profile"]
        if pf:
            memory.merge_profile(lc, USER, pf)
        memory.update_relationship(USER, ext)

    stored = vectors.search(qdrant, USER, embed.embed_query(ec, "何以笙箫默 名场面"), limit=100)
    profile = memory.load_profile(USER)
    corpus_all = [h.content for h in stored] + [json.dumps(profile, ensure_ascii=False)]
    drop = {k for k in NOUNS if not any(k in t for t in corpus_all)}

    probe_out = []
    for probe, need in PROBES:
        top = memory.rerank(vectors.search(qdrant, USER, embed.embed_query(ec, probe)))
        content = [h.content for h in top] + [json.dumps(profile, ensure_ascii=False)]
        ok = all(any(k in t for t in content) for k in need)
        probe_out.append({"探针": probe, "命中": ok,
                          "top1": (content[0] if content else None)})

    rel = memory.load_relationship(USER)
    print(json.dumps({
        "落库记忆数": len(stored),
        "专名缺失": sorted(drop) or "无",
        "画像name": profile.get("name"),
        "画像条数": len(profile.get("stable_facts", [])),
        "open_threads": rel["open_threads"],
        "intimacy": rel["intimacy"],
        "探针": probe_out,
    }, ensure_ascii=False, indent=2))

    print("\n==== 主回复人肉验收 ====")
    for user_text in REPLIES:
        memories = memory.recall(ec, qdrant, USER, user_text)
        rel = memory.load_relationship(USER)
        last = rel.get("last_mood") or {}
        mode = persona.select_mode(last.get("emotion"), last.get("need"))
        sys_prompt = persona.render_system(profile, rel, memories, mode)
        reply = llm.chat(lc, [{"role": "system", "content": sys_prompt},
                              {"role": "user", "content": user_text}])
        print(f"[mode={mode}] 你> {user_text}\n小猪> {reply}\n")


if __name__ == "__main__":
    main()
