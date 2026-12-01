"""人格巩固：世界设定靠聊天长出来。

输入旧人格卡 + 画像事实 + 近期对话，让 LLM 以旧卡为锚合并改写（新证据只增量吸收，
不重写——防"抽错→卡错→演错→再抽错"的漂移回路）。调用方节流：无卡首句后立即一次，
此后每 consolidate_every_turns 轮一次。失败静默返回 None，不挡聊天。
"""

import json
import logging

from core import memory

log = logging.getLogger(__name__)

CONSOLIDATE_SYSTEM = """你是角色设定维护器。输入 JSON：当前人格卡、画像事实、近期对话。输出合并改写后的人格卡 JSON（不要输出任何多余文字）：
{"name": str|null, "persona_card": str}
规则：
- 旧卡是锚：没被新证据明确推翻的内容一律保留，禁止重写风格。
- 近期对话里用户对角色的明确设定要求（如"演一个毒舌的哥哥""以后叫我X"）必须吸收进卡，
  同时更新 TA 对用户的称呼。
- persona_card 300 字内：身份/性格/说话风格/口头禅/与用户的关系/禁忌，不写剧情流水。
- 画像事实与近期对话冲突时以对话为准；拿不准的不要加。"""


def consolidate_persona(llm_client, memory_id: str, *, recent_dialog: list[dict],
                        profile: dict | None = None) -> str | None:
    """巩固一次人格卡；返回新卡文本（无变化/失败返回 None）。"""
    from core import llm
    profile = profile if profile is not None else memory.load_profile(memory_id)
    prompt = json.dumps({
        "当前人格卡": {"name": profile.get("persona_name"),
                      "persona_card": profile.get("persona_card") or ""},
        "画像事实": profile.get("stable_facts", []),
        "近期对话": recent_dialog,
    }, ensure_ascii=False)
    try:
        raw = llm.chat(llm_client, [
            {"role": "system", "content": CONSOLIDATE_SYSTEM},
            {"role": "user", "content": prompt},
        ], temperature=0.1)
        card = llm.loads_json(raw)
    except Exception as e:
        log.warning("人格巩固失败 memory=%s: %s", memory_id, e)
        return None
    text = (card.get("persona_card") or "").strip() if isinstance(card, dict) else ""
    if not text:
        return None
    profile["persona_card"] = text
    if isinstance(card.get("name"), str) and card["name"].strip():
        profile["persona_name"] = card["name"].strip()
    memory.save_profile(memory_id, profile)
    return text


def should_consolidate(profile: dict | None, turns: int, every: int) -> bool:
    """无卡 → 首轮后立即；有卡 → 每 every 轮一次。turns 为已完成轮数。"""
    card = (profile or {}).get("persona_card") or ""
    return not card.strip() or (turns > 0 and turns % every == 0)
