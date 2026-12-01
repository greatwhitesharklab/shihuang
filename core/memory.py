"""记忆层：召回重排、写入、画像合并、关系状态 EMA。

状态分两处放：画像/关系状态是"整体改写"的状态 → JSON；
情景记忆是"检索"的状态 → Qdrant。
"""

import json
import time
from pathlib import Path

from core import vectors
from core.config import MEM
from core.embed import embed_query, embed_texts
from core.llm import Extraction, Fact, chat, loads_json

# ---------- per-user JSON 状态 ----------

DEFAULT_PROFILE: dict = {"name": None, "stable_facts": []}
DEFAULT_RELATIONSHIP: dict = {
    "intimacy": 30.0,
    "mood_baseline": "calm",
    "open_threads": [],
    "inside_jokes": [],
    "last_mood": None,
}


def user_dir(user_id: str) -> Path:
    d = MEM.users_dir / user_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_json(path: Path, default: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(default))  # deep copy


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_profile(user_id: str) -> dict:
    return _load_json(user_dir(user_id) / "profile.json", DEFAULT_PROFILE)


def save_profile(user_id: str, profile: dict) -> None:
    _save_json(user_dir(user_id) / "profile.json", profile)


def load_relationship(user_id: str) -> dict:
    return _load_json(user_dir(user_id) / "relationship.json", DEFAULT_RELATIONSHIP)


def save_relationship(user_id: str, rel: dict) -> None:
    _save_json(user_dir(user_id) / "relationship.json", rel)


# ---------- 召回 ----------


def rerank(hits: list[vectors.MemoryHit], now: float | None = None) -> list[vectors.MemoryHit]:
    """多路合成打分：向量相似 * w1 + 重要度 * w2 + 时间近因 * w3，取 top_k。"""
    now = now if now is not None else time.time()

    def score(h: vectors.MemoryHit) -> float:
        days = max(0.0, (now - h.created_at) / 86400)
        recency = 0.5 ** (days / MEM.recency_halflife_days)
        return (MEM.w_vector * h.score
                + MEM.w_importance * h.importance
                + MEM.w_recency * recency)

    return sorted(hits, key=score, reverse=True)[: MEM.recall_top_k]


def recall(embed_client, qdrant, user_id: str, query: str) -> list[vectors.MemoryHit]:
    vec = embed_query(embed_client, query)
    return rerank(vectors.search(qdrant, user_id, vec))


# ---------- 写入 ----------


def remember(embed_client, qdrant, user_id: str, extraction: Extraction, *,
             now: float | None = None) -> int:
    """抽取结果落库（profile 类走画像合并，不入向量库）。返回写入条数。"""
    now = now if now is not None else time.time()
    facts = [f for f in extraction.facts if f.kind != "profile"]
    if not facts:
        return 0
    items = [
        {"content": f.content, "kind": f.kind, "importance": f.importance,
         "source": f.source, "created_at": now}
        for f in facts
    ]
    vecs = embed_texts(embed_client, [it["content"] for it in items])
    vectors.upsert(qdrant, user_id, items, vecs)
    return len(items)


MERGE_SYSTEM = """你是画像维护器。输入旧画像 JSON 与新事实列表，输出合并后的完整画像 JSON。
规则：
- 只合并，不臆造；旧事实除非被新事实明确推翻，否则保留。
- 稳定事实放 stable_facts 数组；冲突的以新为准并删除旧条目。
- name 字段放对用户的称呼，不知道就保持 null。
- 输出严格 JSON，不要任何多余文字。
"""


def merge_profile(llm_client, user_id: str, new_facts: list[Fact]) -> dict:
    """画像合并：LLM 整体改写。仅当有 profile 类新事实时调用。"""
    profile = load_profile(user_id)
    prompt = json.dumps({"旧画像": profile,
                         "新事实": [f.model_dump() for f in new_facts]},
                        ensure_ascii=False)
    raw = chat(llm_client, [
        {"role": "system", "content": MERGE_SYSTEM},
        {"role": "user", "content": prompt},
    ], temperature=0.1)
    merged = loads_json(raw)
    save_profile(user_id, merged)
    return merged


# ---------- 关系状态 ----------


def update_relationship(user_id: str, extraction: Extraction) -> dict:
    """EMA 平滑更新；intimacy_delta 是小步信号，不直接改基线。"""
    rel = load_relationship(user_id)
    upd = extraction.relationship_updates
    rel["intimacy"] = round(
        max(0.0, min(100.0, rel["intimacy"] + MEM.ema_alpha * upd.intimacy_delta)), 1)
    rel["last_mood"] = {"emotion": extraction.user_emotion,
                        "intensity": extraction.intensity,
                        "need": extraction.need}
    if upd.open_thread_add:
        rel["open_threads"].append(upd.open_thread_add)
    if upd.open_thread_close:
        rel["open_threads"] = [t for t in rel["open_threads"] if t != upd.open_thread_close]
    rel["open_threads"] = rel["open_threads"][-MEM.max_open_threads:]
    if upd.inside_joke and upd.inside_joke not in rel["inside_jokes"]:
        rel["inside_jokes"].append(upd.inside_joke)
    # 原话时刻双写的常驻侧：Qdrant 保按问召回，这里保不问也能回勾；没有 moment 不动 JSON
    moments = list(rel.get("moments", []))
    for f in extraction.facts:
        if f.kind == "moment" and f.content not in moments:
            moments.append(f.content)
    if len(moments) > len(rel.get("moments", [])):
        rel["moments"] = moments[-MEM.max_moments:]
    if upd.mood_note:
        rel.setdefault("mood_notes", []).append({"at": time.time(), "note": upd.mood_note})
    save_relationship(user_id, rel)
    return rel
