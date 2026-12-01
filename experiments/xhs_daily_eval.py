"""目标场景测试：小仙女日常（小红书风大杂烩）。

ground truth = 剧本专名：水逆/INFP/安福路/猫"年糕"/MAC 小辣椒/《心动的信号》/
双十一面膜/辞职自由撰稿/体重目标/剧本杀。
12 轮台词跨 14/7/0 天三会话 → 专名覆盖、探针 hit、thread 合理数、语气验收。
跑法：.venv/bin/python experiments/xhs_daily_eval.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import embed, llm, memory, persona, vectors  # noqa: E402

USER = "xhs-daily-eval"
ACK = "哈哈哈然后呢？"

SCRIPT = [
    (14, "水逆终于结束了！我这 INFP 最近真的倒霉透顶", ["水逆", "INFP"]),
    (14, "上周在安福路 citywalk 捡到一只流浪猫，带回家了，取名年糕", ["年糕"]),
    (14, "MAC 小辣椒这个色号我真的会回购一辈子，黄皮亲妈", ["小辣椒"]),
    (7, "在看《心动的信号》，嗑到大结局那对 CP 了，锁死", ["心动的信号"]),
    (7, "年糕昨晚踩我脸把我踩醒，但它是猫猫它能有什么错", ["年糕"]),
    (7, "双十一囤的面膜到货了，早C晚A 坚持第三周，皮肤真的有变好", ["双十一"]),
    (0, "我决定了！下周就提离职，去当自由撰稿人，不想再受这个班味了", ["离职"]),
    (0, "跟你说个喜事：体重终于掉下 100 了，目标再掉五斤", ["五斤"]),
    (0, "年糕疫苗打完了，三针六百多，钱包空了但猫猫健康值了", ["疫苗"]),
    (0, "周末跟闺蜜约了剧本杀，玩情感本，纸巾都备好了", ["剧本杀"]),
    (0, "今天上班纯摸鱼，就等着提离职那天", []),
    (0, "对了水逆期间丢的那只 AirPods 居然在沙发缝里找到了", ["AirPods"]),
]

PROBES = [
    ("我的猫叫什么来着？", ["年糕"]),
    ("我最近在追什么综艺来着？", ["心动的信号"]),
    ("我是什么 MBTI 来着？", ["INFP"]),
    ("我最近做了个什么大决定来着？", ["离职"]),
    ("我常用的口红是哪个色号来着？", ["小辣椒"]),
]

REPLIES = [
    "感觉水逆又找上我了，倒霉一天，救命",
    "年糕今天一整天都不理我，是不是不喜欢我了，好失落",
    "你说我真该提离职去当自由撰稿人吗，又有点怂",
]

NOUNS = ["水逆", "INFP", "年糕", "安福路", "小辣椒", "心动的信号", "离职", "剧本杀", "AirPods"]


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

    stored = vectors.search(qdrant, USER, embed.embed_query(ec, "猫 综艺 口红 离职"), limit=100)
    profile = memory.load_profile(USER)
    corpus_all = [h.content for h in stored] + [json.dumps(profile, ensure_ascii=False)]
    drop = {k for k in NOUNS if not any(k in t for t in corpus_all)}

    probe_out = []
    for probe, need in PROBES:
        top = memory.rerank(vectors.search(qdrant, USER, embed.embed_query(ec, probe)))
        content = [h.content for h in top] + [json.dumps(profile, ensure_ascii=False)]
        probe_out.append({"探针": probe, "命中": all(any(k in t for t in content) for k in need),
                          "top1": content[0] if content else None})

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
