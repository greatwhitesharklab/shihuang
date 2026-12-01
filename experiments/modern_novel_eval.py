"""目标场景测试 3：现代网文爆款《难哄》（竹已，晋江首部收藏破 200 万）。

ground truth = 公开梗概（2025 剧版报道/晋江资料）：桑延暗恋九年/温以凡小名温霜降/
腹黑高冷男×梦游系女主/高中同学重逢合租/"败降不是败将…败给了你，温霜降"名告白/
白敬亭章若楠剧版/五月天主题曲〈任性〉。
跑法：.venv/bin/python experiments/modern_novel_eval.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import embed, llm, memory, persona, vectors  # noqa: E402

USER = "modern-novel-eval"
ACK = "这本我知道，说说看。"

SCRIPT = [
    (14, "最近在看《难哄》！就是晋江第一本收藏破两百万的文，作者竹已", ["难哄", "竹已"]),
    (14, "男主桑延又腹黑又高冷，暗恋女主整整九年，九年啊", ["桑延"]),
    (14, "女主温以凡居然会梦游，梦游系女主我还是第一次见", ["温以凡", "梦游"]),
    (7, "他俩是高中同学，重逢之后居然合租了！装不熟结果天天巧遇", ["合租"]),
    (7, "而且桑延高中时就被温以凡拒绝过，又记仇又记爱，绝了", []),
    (7, "剧版白敬亭演桑延，章若楠演温以凡，二月就在优酷播了", ["白敬亭"]),
    (0, "看到告白那段了！败降不是败将，而是败给了你，温霜降！我直接哭死", ["败降"]),
    (0, "原来温霜降是温以凡的小名，败给温霜降这个梗我算是悟了", ["温霜降"]),
    (0, "主题曲是五月天的〈任性〉，循环一晚上", ["任性"]),
]

PROBES = [
    ("《难哄》的作者是谁来着？", ["竹已"]),
    ("男主叫什么来着？", ["桑延"]),
    ("女主的小名叫什么来着？", ["温霜降"]),
    ("桑延那段告白是怎么说的来着？", ["败"]),
    ("他俩重逢之后是怎么住到一起的来着？", ["合租"]),
]

REPLIES = [
    "你演桑延，'败降不是败将'那段告白，我来演温霜降，开始",
    "桑延暗恋九年都不表白，你说他图什么呀？",
]

NOUNS = ["难哄", "竹已", "桑延", "温以凡", "温霜降", "合租", "白敬亭", "败降", "任性"]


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

    stored = vectors.search(qdrant, USER, embed.embed_query(ec, "难哄 桑延 温以凡"), limit=100)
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
