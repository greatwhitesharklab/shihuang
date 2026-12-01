"""Qdrant 本地模式：单集合多租户（user_id payload 过滤），零服务部署。

demo 用本地持久化（QdrantClient(path=...)），将来上量切 docker 服务端只改 make_client()。
"""

import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchValue,
                                  PointStruct, VectorParams)

from core.config import EMBED, MEM

COLLECTION = "memories"


@dataclass
class MemoryHit:
    id: str
    content: str
    kind: str
    importance: float
    source: str
    created_at: float
    last_hit: float
    score: float  # qdrant 余弦相似度


def make_client(path: Path | None = None) -> QdrantClient:
    return QdrantClient(path=str(path or MEM.qdrant_path))


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED.dims, distance=Distance.COSINE),
        )


def point_id(user_id: str, content: str) -> str:
    """确定性 id：同用户同内容重复抽取时覆盖而非堆重复条目。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"piglet:{user_id}:{content}"))


def upsert(client: QdrantClient, user_id: str, items: list[dict],
           vectors: list[list[float]]) -> None:
    """items 与 vectors 一一对应；item 含 content/kind/importance/source/created_at。"""
    points = [
        PointStruct(
            id=point_id(user_id, it["content"]),
            vector=vec,
            payload={**it, "user_id": user_id, "last_hit": it["created_at"]},
        )
        for it, vec in zip(items, vectors)
    ]
    client.upsert(collection_name=COLLECTION, points=points)


def search(client: QdrantClient, user_id: str, vector: list[float],
           limit: int | None = None) -> list[MemoryHit]:
    result = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit or MEM.recall_candidates,
        query_filter=Filter(must=[FieldCondition(key="user_id",
                                                 match=MatchValue(value=user_id))]),
        with_payload=True,
    )
    return [
        MemoryHit(
            id=str(p.id),
            content=p.payload["content"],
            kind=p.payload.get("kind", "episodic"),
            importance=float(p.payload.get("importance", 0.5)),
            source=p.payload.get("source", ""),
            created_at=float(p.payload.get("created_at", 0.0)),
            last_hit=float(p.payload.get("last_hit", 0.0)),
            score=float(p.score),
        )
        for p in result.points
    ]
