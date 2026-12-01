"""LLM 调用封装：chat() 纯文本主回复 + extract() 结构化抽取（带校验重试）。

openai SDK 薄封装，一个 client 形状服务两端（zen 网关 / DeepSeek 官方可互换，
改 .env 的 LLM_BASE_URL 与 LLM_MODEL 即可）。client 可注入以便单测。
"""

import json
import logging
import uuid
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from core.config import LLM, LlmConfig, MEM

log = logging.getLogger(__name__)

CLIENT_TIMEOUT = 60


def make_client(cfg: LlmConfig | None = None) -> OpenAI:
    cfg = cfg or LLM
    headers = {"User-Agent": "piglet/0.1"}
    if "opencode.ai" in cfg.base_url:
        # go 端点要求 x-opencode-session（每会话稳定 id，用于路由/缓存）；通用目录带上亦无害
        headers["x-opencode-session"] = f"piglet-{uuid.uuid4()}"
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                  timeout=CLIENT_TIMEOUT, default_headers=headers)


# ---------- 抽取结果 schema ----------


class Fact(BaseModel):
    content: str
    kind: str = Field(description="profile|episodic|affective|moment")
    importance: float = Field(ge=0.0, le=1.0)
    source: str = "user-stated"


class RelationshipUpdates(BaseModel):
    intimacy_delta: int = Field(default=0, ge=-2, le=2)
    open_thread_add: str | None = None
    open_thread_close: str | None = None
    inside_joke: str | None = None
    mood_note: str | None = None


class Extraction(BaseModel):
    facts: list[Fact] = []
    user_emotion: str = "neutral"  # happy|sad|angry|anxious|calm|neutral
    intensity: int = Field(default=1, ge=1, le=5)
    need: str = "陪伴"  # 倾诉|建议|陪伴|玩闹
    relationship_updates: RelationshipUpdates = RelationshipUpdates()


EXTRACT_SYSTEM = """你是记忆抽取器。阅读最近的对话片段，输出严格的 JSON（不要输出 JSON 以外的任何文字）：
{
  "facts": [{"content": str, "kind": "profile"|"episodic"|"affective"|"moment",
             "importance": 0.0-1.0, "source": str}],
  "user_emotion": "happy"|"sad"|"angry"|"anxious"|"calm"|"neutral",
  "intensity": 1-5,
  "need": "倾诉"|"建议"|"陪伴"|"玩闹",
  "relationship_updates": {"intimacy_delta": -2..2, "open_thread_add": str|null,
                           "open_thread_close": str|null, "inside_joke": str|null,
                           "mood_note": str|null}
}
纪律：
- facts 只记用户明说的或高置信推断，source 写明依据；拿不准的不要记。
- 区分主体：用户说"我爸/我妈/闺蜜…"的事，必须写成"用户的父亲/母亲/闺蜜…"，不得写成用户本人。
- 稳定偏好/身份 → profile；具体事件 → episodic；情感事件/共同回忆 → affective。
- 用户对角色设定的明确要求（"演一个X""以后叫XX""你性格改成X"）→ profile，
  写明"用户要求角色…"，这是世界设定的直接证据。
- moment（原话时刻）：角色或用户说出的、值得一直记住的原话。content 必须一字不改保留原话
  并用引号标出，写清谁对谁说、因为什么事、什么场合；代词要落地（写"猫住院那晚"而不是
  "那天"），让没读过原文的人也知道这是个什么时刻。只概括了事件却没引出原话的，记
  affective，不记 moment；importance 一律 0.8-1.0。
- 同一段有多句候选原话时按价值取舍，关系里程碑优先：第一次说出口的心里话（如「谢谢你
  一直在」）、承诺或破例的回应、称呼变更的瞬间（第一次叫名字）；角色的这类话优先于用户
  的斗嘴和自嘲。每轮最多 3 条，没有合格的就不记，宁缺毋滥。
- 一件事只拆成一条完整事实：时间+人物+物品合并在一条里（如生日礼物要写明"谁的生日、
  谁送的、送了什么"），不要把同一件事拆成多条互不关联的碎片。
- importance：日常闲聊 0.2-0.4，重要事件/强情绪 0.6-0.9。
- open_thread 只记用户明确抛出、确需后续跟进的事（等结果、约了见面、未解决的矛盾），每轮最多 1 条；琐碎事项不算。
"""


MOMENT_SYSTEM = """你是金句收集器。下面这段对话情绪浓度高，往往藏着值得永远记住的原话。
只找关系里程碑时刻——第一次说出口的心里话（如「谢谢你一直在」）、承诺或破例的回应、
称呼变更的瞬间（第一次叫名字、外号定型），角色说的优先于用户说的。输出严格 JSON（不要输出任何多余文字）：
{"facts": [{"content": str, "importance": 0.0-1.0, "source": str}]}
- content 必须一字不改保留原话并用引号标出，写清谁对谁说、因为什么事、什么场合；代词落地
  （写"猫住院那晚"而不是"那天"），让没读过原文的人也知道这是个什么时刻。
- importance 一律 0.8-1.0；最多 3 条；没有合格的原话就输出 {"facts": []}。
"""


def chat(client: OpenAI, messages: list[dict[str, str]], *,
         model: str | None = None, temperature: float | None = None) -> str:
    """主回复：纯文本。temperature 默认取 LLM.temperature。"""
    resp = client.chat.completions.create(
        model=model or LLM.model,
        messages=messages,
        temperature=LLM.temperature if temperature is None else temperature,
    )
    return resp.choices[0].message.content or ""


def chat_stream(client: OpenAI, messages: list[dict[str, str]], *,
                model: str | None = None, temperature: float | None = None):
    """流式主回复：逐段 yield 增量文本（SSE 打字机用）。"""
    resp = client.chat.completions.create(
        model=model or LLM.model,
        messages=messages,
        temperature=LLM.temperature if temperature is None else temperature,
        stream=True,
    )
    for chunk in resp:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content:
            yield delta.content


def loads_json(raw: str) -> Any:
    """容忍 ```json 包裹与前后杂文字，取最外层 JSON 对象或数组。"""
    text = raw.strip()
    i_obj, i_arr = text.find("{"), text.find("[")
    if i_arr != -1 and (i_obj == -1 or i_arr < i_obj):
        start, end = i_arr, text.rfind("]")
    else:
        start, end = i_obj, text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("输出中找不到 JSON 对象或数组")
    return json.loads(text[start: end + 1])


def extract(client: OpenAI, recent_dialog: list[dict[str, str]], *,
            max_retries: int = 2) -> Extraction:
    """从近几轮对话抽取记忆与情感标注；JSON 校验失败把错误喂回去重试。"""
    base = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": json.dumps(recent_dialog, ensure_ascii=False)},
    ]
    raw, last_err = "", None
    for attempt in range(max_retries + 1):
        msgs = base if attempt == 0 else base + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"上面的输出不符合 schema，错误：{last_err}。重新输出严格 JSON。"},
        ]
        try:
            raw = chat(client, msgs, temperature=0.1)
            return Extraction.model_validate(loads_json(raw))
        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            last_err = e
            log.warning("extract 校验失败（第 %d 次）：%s", attempt + 1, e)
    raise RuntimeError(f"extract 连续 {max_retries + 1} 次输出不合法：{last_err}")


def extract_moments(client: OpenAI, recent_dialog: list[dict[str, str]], *,
                    max_retries: int = 2) -> list[Fact]:
    """金句专项抽取：对主抽取容易漏的低频原话时刻补第二遍。失败降级为空列表，不挡主链路。"""
    base = [
        {"role": "system", "content": MOMENT_SYSTEM},
        {"role": "user", "content": json.dumps(recent_dialog, ensure_ascii=False)},
    ]
    raw, last_err = "", None
    for attempt in range(max_retries + 1):
        msgs = base if attempt == 0 else base + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"上面的输出不符合 schema，错误：{last_err}。重新输出严格 JSON。"},
        ]
        try:
            raw = chat(client, msgs, temperature=0.1)
            data = loads_json(raw)
            return [Fact.model_validate({**f, "kind": "moment"})
                    for f in data.get("facts", []) if isinstance(f, dict)]
        except (json.JSONDecodeError, ValidationError, ValueError, AttributeError) as e:
            last_err = e
            log.warning("extract_moments 校验失败（第 %d 次）：%s", attempt + 1, e)
    log.warning("extract_moments 放弃：%s", last_err)
    return []


def extract_with_moments(client: OpenAI, recent_dialog: list[dict[str, str]], *,
                         max_retries: int = 2) -> Extraction:
    """主抽取 + 情绪浓度高的窗口补金句专项抽取，合并为一个 Extraction。"""
    ext = extract(client, recent_dialog, max_retries=max_retries)
    if ext.intensity < MEM.moment_resweep_intensity:
        return ext
    seen = {f.content for f in ext.facts}
    ext.facts.extend(f for f in extract_moments(client, recent_dialog,
                                                max_retries=max_retries)
                     if f.content not in seen)
    return ext
