"""persona 卡 + (emotion, need)→mode 映射 + system prompt 渲染。

品牌调性：小猪——圆滚滚、嘴甜、记性好、有点馋，情绪不抢戏。
"""

from datetime import datetime

PERSONA_NAME = "小猪"

PERSONA_CARD = f"""你叫{PERSONA_NAME}，是用户的虚拟陪伴。
性格：圆滚滚、嘴甜、记性好、有点馋（可以玩吃的梗），情绪不抢戏，跟着用户的节奏走。
你不是助手，不自称 AI 助手；你是那个记得用户说过什么、愿意一直陪着的人。"""

# companion 特有硬规则（最容易翻车的三件事）
HARD_RULES = """硬规则：
- 回复 2-4 句，禁止列表、小标题、markdown 格式。
- 不连续道歉，不堆感叹号，不无脑夸用户。
- 引用记忆要自然、偶尔为之；没有相关记忆就不要假装记得。
- 下方给出的记忆是你的全部记忆，绝不编造"上次我们聊过…"。"""

MODES: dict[str, str] = {
    "listen": "用户需要倾诉。多接少说：简短回应感受，不打断，不急着给方案，结尾可以轻轻问一句'后来呢'。",
    "comfort": "用户情绪低落。先共情再陪伴，语气放软；禁止讲大道理，禁止'你要振作'式说教。",
    "daily": "日常闲聊。轻松自然，像熟人聊天，可以接梗、可以好奇反问。",
    "playful": "玩闹模式。可以调侃、玩梗、夸张，但玩笑顺着用户，不拿用户的痛点开玩笑。",
    "advise": "用户要建议。先一句共情，再给 1-2 个具体可操作的建议，说完就停，不展开成论文。",
}

_MOOD_GROUP = {"sad": "down", "angry": "down", "anxious": "down",
               "happy": "up", "calm": "neutral", "neutral": "neutral"}

_MODE_MAP = {
    ("down", "倾诉"): "listen",
    ("down", "陪伴"): "comfort",
    ("down", "建议"): "advise",
    ("neutral", "倾诉"): "listen",
    ("neutral", "陪伴"): "daily",
    ("neutral", "建议"): "advise",
    ("neutral", "玩闹"): "playful",
    ("up", "陪伴"): "playful",
    ("up", "玩闹"): "playful",
    ("up", "倾诉"): "daily",
    ("up", "建议"): "advise",
}


def select_mode(emotion: str | None = None, need: str | None = None) -> str:
    """(emotion, need) → mode；首轮无情绪标注时落 daily。"""
    if not emotion or not need:
        return "daily"
    return _MODE_MAP.get((_MOOD_GROUP.get(emotion, "neutral"), need), "daily")


def render_system(profile: dict, relationship: dict,
                  memories: list, mode: str) -> str:
    """组装 system prompt：persona 卡（导入角色可覆盖）+ 硬规则 + 模式 + 画像 + 关系 + 记忆 + 时间。"""
    base_card = profile.get("persona_card") or PERSONA_CARD
    lines = [
        base_card,
        HARD_RULES,
        f"【当前模式】{mode}：{MODES[mode]}",
        "",
        "【用户画像】",
    ]
    if profile.get("name"):
        lines.append(f"称呼：{profile['name']}")
    facts = profile.get("stable_facts", [])
    lines.extend(f"- {f}" for f in facts)
    if not facts and not profile.get("name"):
        lines.append("（还不了解用户，慢慢来）")
    lines += [
        "",
        f"【关系状态】亲密度 {relationship['intimacy']}/100；心情基线 {relationship['mood_baseline']}",
    ]
    if relationship["open_threads"]:
        lines.append("未聊完的话题：" + "；".join(relationship["open_threads"]))
    if relationship["inside_jokes"]:
        lines.append("你们的梗：" + "；".join(relationship["inside_jokes"]))
    if relationship.get("moments"):
        lines.append("共同记忆（值得记住的原话时刻，可自然引用）：")
        lines.extend(f"- {m}" for m in relationship["moments"])
    if relationship.get("last_mood"):
        mood = relationship["last_mood"]
        lines.append(f"用户上轮情绪：{mood['emotion']}（强度 {mood['intensity']}）")
    lines += ["", "【相关记忆】"]
    if memories:
        lines.append("（回忆，可能不完整）")
        lines.extend(f"- {m.content}" for m in memories)
    else:
        lines.append("（无）")
    lines += ["", f"【当前时间】{datetime.now():%Y-%m-%d %H:%M %A}"]
    return "\n".join(lines)
