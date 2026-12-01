"""小猪 CLI 入口（网页壳见 webapp.py）。"""

import logging
import sys

from core.config import EMBED, LLM
from core.session import ChatSession

logging.basicConfig(level=logging.WARNING)


def main() -> None:
    user_id = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if not LLM.api_key or not EMBED.api_key:
        sys.exit("缺 key：复制 .env.example 为 .env，填写 LLM_API_KEY 与 DASHSCOPE_API_KEY")
    session = ChatSession(user_id)
    print(f"小猪 · 用户={user_id} · 模型={LLM.model} · Ctrl-D 退出")
    while True:
        try:
            text = input("\n你> ").strip()
        except EOFError:
            print("\n小猪先去睡啦，晚安。")
            break
        if not text:
            continue
        reply = session.handle(text)
        print(f"\n小猪> {reply}")


if __name__ == "__main__":
    main()
