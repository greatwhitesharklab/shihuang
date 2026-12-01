"""目标场景测试：小红书风多会话陪伴对话（霸总文/闺蜜/奶茶/工作吐槽）。

脚本化对白即 ground truth：三人称专名（书名/男主/闺蜜/相亲对象/饮品）必须可召回。
量化：专名落库率、探针 hit@8、时间近因（杨枝甘露→生椰拿铁 偏好更新）、画像、open_thread 数；
另出 2 条主回复人肉验收语气（记忆引用 + 玩闹模式）。
跑法：.venv/bin/python experiments/xhs_dialog_eval.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import embed, llm, memory, persona, vectors  # noqa: E402

USER = "xhs-eval"
ACK = "哈哈这个我有印象，后来呢？"

# (days_ago, 台词, 期望落库关键词)
SCRIPT = [
    (14, "救命！我最近迷上一本霸总文《暗涌》，男主霍司砚简直了，冷面霸总只对女主低头", ["暗涌", "霍司砚"]),
    (14, "我叫糖糖。我闺蜜悠悠都笑我磕小说磕魔怔了", ["悠悠"]),
    (14, "上班好累，每天靠一杯杨枝甘露续命，公司楼下那家超好喝", ["杨枝甘露"]),
    (7, "《暗涌》更新了！霍司砚吃醋那段我反复看了八遍", ["吃醋"]),
    (7, "悠悠非要给我介绍个相亲对象，约了下周见面，有点紧张", ["相亲"]),
    (7, "今天开会被领导批了，项目一团乱麻，emo", []),
    (0, "相亲回来啦！那个男生叫程远，居然还挺聊得来", ["程远"]),
    (0, "《暗涌》快完结了，作者说会有番外", ["番外"]),
    (0, "杨枝甘露喝腻了，最近改喝生椰拿铁续命", ["生椰拿铁"]),
]

# (探针, 期望全部命中的关键词列表)
PROBES = [
    ("我上次迷的那本霸总文叫什么来着？", ["暗涌"]),
    ("悠悠给我介绍的那个相亲对象怎么样了？", ["程远"]),
    ("我闺蜜叫什么来着？", ["悠悠"]),
    ("我最近喝什么续命来着？", ["生椰拿铁"]),  # 近因应压过杨枝甘露
    ("我最近是不是有心事？", []),
]

REPLIES = [  # 人肉验收语气
    "我来演女主，你演霍司砚，电梯那段名场面给我演一下！",
    "唉，相亲之后反而更纠结了，你说我要不要主动找程远聊天？",
]


def main():
    ec, lc = embed.make_client(), llm.make_client()
    qdrant = vectors.make_client()
    vectors.ensure_collection(qdrant)
    base = time.time()

    for days_ago, utterance, keys in SCRIPT:
        now = base - days_ago * 86400
        ext = llm.extract(lc, [{"role": "user", "content": utterance},
                               {"role": "assistant", "content": ACK}])
        memory.remember(ec, qdrant, USER, ext, now=now)
        pf = [f for f in ext.facts if f.kind == "profile"]
        if pf:
            memory.merge_profile(lc, USER, pf)
        memory.update_relationship(USER, ext)

    stored = vectors.search(qdrant, USER, embed.embed_query(ec, "霸总文 闺蜜 奶茶"), limit=100)
    text = [h.content for h in stored]
    profile = memory.load_profile(USER)
    # 画像类专名只进 JSON 不入向量库（设计使然），覆盖检查必须合并两处
    corpus_all = text + [json.dumps(profile, ensure_ascii=False)]
    drop = {k for k in ("暗涌", "霍司砚", "悠悠", "程远", "杨枝甘露", "生椰拿铁")
            if not any(k in t for t in corpus_all)}

    probe_out = []
    for probe, need in PROBES:
        top = memory.rerank(vectors.search(qdrant, USER, embed.embed_query(ec, probe)))
        content = [h.content for h in top]
        ok = all(any(k in t for t in content) for k in need) if need else len(top) > 0
        drink_rank = next((i + 1 for i, t in enumerate(content) if "生椰拿铁" in t), None)
        probe_out.append({"探针": probe, "命中": ok, "top1": content[0] if content else None,
                          "生椰拿铁排名": drink_rank})

    rel = memory.load_relationship(USER)

    print(json.dumps({
        "落库记忆数": len(stored),
        "专名缺失": sorted(drop) or "无",
        "画像name": profile.get("name"),
        "画像stable_facts": profile.get("stable_facts", []),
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
