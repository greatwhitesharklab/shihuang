"""百炼 text-embedding-v4 封装：批量 ≤10 条自动切批 + 指数退避重试。"""

import logging
import time

from openai import OpenAI

from core.config import EMBED, EmbedConfig

log = logging.getLogger(__name__)

CLIENT_TIMEOUT = 30


def make_client(cfg: EmbedConfig | None = None) -> OpenAI:
    cfg = cfg or EMBED
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=CLIENT_TIMEOUT)


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """批量向量化。返回顺序与输入一致；百炼 v4 单请求上限 10 条，自动切批。"""
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED.batch_size):
        batch = texts[i: i + EMBED.batch_size]
        resp = None
        for attempt in range(3):
            try:
                resp = client.embeddings.create(
                    model=EMBED.model, input=batch, dimensions=EMBED.dims)
                break
            except Exception as e:  # 网关/限流类错误统一退避重试
                if attempt == 2:
                    raise
                wait = 2 ** attempt
                log.warning("embed 批次失败，%ds 后重试：%s", wait, e)
                time.sleep(wait)
        out.extend(d.embedding for d in resp.data)
    return out


def embed_query(client: OpenAI, text: str) -> list[float]:
    return embed_texts(client, [text])[0]
