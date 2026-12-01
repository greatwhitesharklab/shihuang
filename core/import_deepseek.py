"""DeepSeek 导出导入器：官方 JSON / 旧版 CSV → 通用导入中间格式。

中间格式：[{"role": "user"|"assistant", "content": str, "ts": epoch|None}, ...]

官方导出（export_format_version 3）schema（2026-11-26 实测，Fred 账号样本）：
  manifest.json = {"export_format_version": 3}
  user.json     = {user_id, email, mobile, oauth_profiles}
  chat_sessions/<uuid>.json = {id, title, pinned, inserted_at, updated_at,
                               messages: [{id, role: USER|ASSISTANT, inserted_at: ISO8601,
                                           fragments: [{type, content}]}]}
  fragment 枚举：REQUEST(用户正文)/RESPONSE(助手正文)/THINK/TOOL_SEARCH/TOOL_IMAGE_SEARCH/
                TOOL_OPEN/TOOL_FIND/READ_LINK/FILE/CONTENT_RISK/TEMPLATE_RESPONSE。
                中间格式只取 REQUEST/RESPONSE，其余视为噪声跳过。
旧版 CSV（2024）：id, time("2024-09-10 09:37:39.493803"), role(assistant 小写), content。

CLI：
  .venv/bin/python -m core.import_deepseek list --dir data/samples/official
  .venv/bin/python -m core.import_deepseek import --dir data/samples/official \
      --title-contains 关键词 --last 80 --out data/import/rp.json
  .venv/bin/python -m core.import_deepseek import --csv data/samples/old/chat.csv --out data/import/old.json
"""

import argparse
import csv
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SHARE_API = "https://chat.deepseek.com/api/v0/share/content?share_id={}"
# 2026-11-26 实测：share/content 为公开 GET，无登录、无 PoW；schema 同官方导出，
# inserted_at 为 epoch 浮点。

SKIP_TYPES = {"THINK", "TOOL_SEARCH", "TOOL_IMAGE_SEARCH", "TOOL_OPEN",
              "TOOL_FIND", "READ_LINK", "FILE", "CONTENT_RISK", "TEMPLATE_RESPONSE"}


def _fragments_to_content(fragments: list[dict]) -> tuple[str | None, str | None]:
    """拆 fragments → (user_content, assistant_content)；噪声类型丢弃。"""
    req, resp = [], []
    for fr in fragments or []:
        t, c = fr.get("type"), fr.get("content")
        if not c:
            continue
        if t == "REQUEST":
            req.append(c)
        elif t == "RESPONSE":
            resp.append(c)
    return ("\n".join(req) or None), ("\n".join(resp) or None)


def _ts(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_official_session(path: Path) -> dict | None:
    """单会话 → {title, started_at, messages:[中间格式]}；无正文消息返回 None。"""
    s = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(s, dict):  # chat_session_index.json 顶层是 list，跳过
        return None
    # 防御：索引文件里 messages 元素可能不是 dict
    messages_raw = [m for m in (s.get("messages") or []) if isinstance(m, dict)]
    messages = []
    for m in sorted(messages_raw,
                    key=lambda x: (str(x.get("inserted_at") or ""), str(x.get("id") or ""))):
        content = _fragments_to_content(m.get("fragments"))
        role = m.get("role")
        if role == "USER" and content[0]:
            messages.append({"role": "user", "content": content[0], "ts": _ts(m.get("inserted_at"))})
        elif role == "ASSISTANT" and content[1]:
            messages.append({"role": "assistant", "content": content[1], "ts": _ts(m.get("inserted_at"))})
    if not messages:
        return None
    return {"title": s.get("title") or path.stem,
            "session_id": s.get("id"),
            "started_at": _ts(s.get("inserted_at")),
            "messages": messages}


def iter_official_sessions(dir_path: Path):
    base = Path(dir_path)
    # 支持传导出根目录（会话在 chat_sessions/ 子目录）或直接传 chat_sessions 目录
    pattern_dir = base / "chat_sessions" if (base / "chat_sessions").is_dir() else base
    for p in sorted(pattern_dir.glob("*.json")):
        try:
            session = parse_official_session(p)
        except (json.JSONDecodeError, OSError):
            continue
        if session:
            yield session


def parse_share_payload(payload: dict) -> dict | None:
    """share/content 响应 → {title, messages:[中间格式]}；无正文返回 None。"""
    biz = (payload.get("data") or {}).get("biz_data") or {}
    raw = [m for m in (biz.get("messages") or []) if isinstance(m, dict)]
    messages = []
    for m in sorted(raw, key=lambda x: (x.get("inserted_at") or 0, x.get("message_id") or 0)):
        user_c, asst_c = _fragments_to_content(m.get("fragments"))
        role, ts = m.get("role"), m.get("inserted_at")
        ts = float(ts) if isinstance(ts, (int, float)) else _ts(ts)
        if role == "USER" and user_c:
            messages.append({"role": "user", "content": user_c, "ts": ts})
        elif role == "ASSISTANT" and asst_c:
            messages.append({"role": "assistant", "content": asst_c, "ts": ts})
    if not messages:
        return None
    return {"title": biz.get("title") or "share", "messages": messages}


def fetch_share(share_id: str, timeout: int = 30) -> dict | None:
    """拉取分享会话。share_id 可传完整链接或纯 id。"""
    req = urllib.request.Request(SHARE_API.format(share_id), headers={
        "User-Agent": "Mozilla/5.0", "Accept": "application/json",
        "Referer": f"https://chat.deepseek.com/share/{share_id}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    return parse_share_payload(payload)


def parse_old_csv(path: Path) -> list[dict]:
    """旧版 chat.csv → 中间格式。"""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            role = (row.get("role") or "").strip().lower()
            content = (row.get("content") or "").strip()
            if not content or role not in {"user", "assistant", "human", "ai"}:
                continue
            role = "user" if role in {"user", "human"} else "assistant"
            ts = None
            try:
                ts = datetime.fromisoformat(row.get("time")).timestamp()
            except (ValueError, TypeError):
                pass
            out.append({"role": role, "content": content, "ts": ts})
    return out


def keep_last(messages: list[dict], n: int) -> list[dict]:
    return messages[-n:] if n and n < len(messages) else messages


def main():
    ap = argparse.ArgumentParser(description="DeepSeek 导出 → 通用中间格式")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_list = sub.add_parser("list", help="列出官方导出中的会话（按消息数排序）")
    ap_list.add_argument("--dir", required=True)

    ap_imp = sub.add_parser("import", help="导出单个会话/CSV 为中间格式 JSON")
    ap_imp.add_argument("--dir", help="官方导出 chat_sessions 目录")
    ap_imp.add_argument("--title-contains", default=None, help="按标题关键词选会话")
    ap_imp.add_argument("--largest", action="store_true", help="选消息数最多的会话")
    ap_imp.add_argument("--last", type=int, default=0, help="只取最后 N 条消息（0=全部）")
    ap_imp.add_argument("--csv", help="旧版 chat.csv 路径")
    ap_imp.add_argument("--share", help="分享链接或 share_id（免登录拉取）")
    ap_imp.add_argument("--out", required=True)

    args = ap.parse_args()

    if args.cmd == "list":
        sessions = list(iter_official_sessions(Path(args.dir)))
        sessions.sort(key=lambda s: -len(s["messages"]))
        for s in sessions[:20]:
            t0 = (datetime.fromtimestamp(s["started_at"]).date()
                  if s["started_at"] else "?")
            print(f"{len(s['messages']):5d} 条  {t0}  {s['title'][:40]}")
        print(f"共 {len(sessions)} 个非空会话")
        return

    out = {"source": None, "messages": []}
    if args.share:
        share_id = args.share.rstrip("/").rsplit("/", 1)[-1]
        session = fetch_share(share_id)
        if not session:
            raise SystemExit("分享内容为空或已失效")
        out["source"] = f"share:{share_id}"
        out["session_title"] = session["title"]
        out["messages"] = keep_last(session["messages"], args.last)
    elif args.csv:
        out["source"] = f"old-csv:{args.csv}"
        out["messages"] = parse_old_csv(Path(args.csv))
    else:
        sessions = list(iter_official_sessions(Path(args.dir)))
        if args.title_contains:
            sessions = [s for s in sessions if args.title_contains in s["title"]]
        if not sessions:
            raise SystemExit("没匹配到会话")
        session = (max(sessions, key=lambda s: len(s["messages"]))
                   if args.largest else sessions[0])
        out["source"] = f"official:{session['title']}"
        out["session_title"] = session["title"]
        out["messages"] = keep_last(session["messages"], args.last)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    span = [m["ts"] for m in out["messages"] if m["ts"]]
    span_s = (f"{time.strftime('%Y-%m-%d', time.localtime(min(span)))} ~ "
              f"{time.strftime('%Y-%m-%d', time.localtime(max(span)))}" if span else "无时间戳")
    print(f"已写出 {args.out}：{len(out['messages'])} 条消息（{span_s}）")


if __name__ == "__main__":
    main()
