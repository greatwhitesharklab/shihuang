"""定稿参数集中地。全部环境变量驱动：改 .env 不改代码。

模型/网关定稿（2026-11-26）：
- LLM 走 opencode zen 通用目录（OpenAI 兼容），模型 deepseek-v4.1-flash（$0.12/M，测试期用；
  go 目录 /inference/go 是编码 agent 专用流量，陪伴场景不用）
- Embedding 走阿里云百炼 compatible-mode，模型 text-embedding-v4，dims=1024
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


@dataclass(frozen=True)
class LlmConfig:
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://opencode.ai/inference/openai/v1"))
    model: str = field(default_factory=lambda: _env("LLM_MODEL", "deepseek-v4.1-flash"))
    temperature: float = 0.8


@dataclass(frozen=True)
class EmbedConfig:
    api_key: str = field(default_factory=lambda: _env("DASHSCOPE_API_KEY", ""))
    base_url: str = field(default_factory=lambda: _env(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    model: str = field(default_factory=lambda: _env("EMBED_MODEL", "text-embedding-v4"))
    dims: int = int(_env("EMBED_DIMS", "1024"))
    batch_size: int = 10  # 百炼 v4 单请求上限 10 条


@dataclass(frozen=True)
class MemoryConfig:
    recall_top_k: int = 10         # 注入 prompt 的记忆条数（8→10：moment 类上线后高质量候选变多，top8 出现 0.005 级截断碰撞）
    recall_candidates: int = 20    # 向量召回候选数，重排后取 top_k
    recent_turns: int = 8          # 原文对话保留近 N 条消息
    # 重排权重：向量相似 / 重要度 / 时间近因
    w_vector: float = 0.60
    w_importance: float = 0.25
    w_recency: float = 0.15
    recency_halflife_days: float = 14.0
    ema_alpha: float = 0.15        # 关系状态平滑系数（防人设情绪跳变）
    max_open_threads: int = 5      # 未完结话题硬上限，超出丢最旧（防 thread 泛滥）
    max_moments: int = 8           # 常驻共同记忆（原话金句）上限，超出丢最旧；向量库不受此限
    consolidate_every_turns: int = 10  # 每 N 轮巩固一次人格卡（聊天长设定）；无卡时首轮后立即巩固
    moment_resweep_intensity: int = 4  # 情绪强度 ≥ 此值的窗口，补一轮金句专项抽取（moment 第二遍）
    qdrant_path: Path = DATA_DIR / "qdrant"
    users_dir: Path = DATA_DIR / "users"


LLM = LlmConfig()
EMBED = EmbedConfig()
MEM = MemoryConfig()

# 演示模式：开启后 /api/config/default 会把 .env 里的 key 下发给浏览器（本地测试免填）。
# 默认关闭 = 访客一律自带 key（BYOK），key 不经服务器。仅在自己的机器上测试时，
# 在 .env 里写 DEMO_MODE=1；任何对外可达的部署都不要开。
DEMO_MODE = _env("DEMO_MODE", "0") == "1"
