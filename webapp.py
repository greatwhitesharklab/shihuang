"""拾荒（内部代号小猪）网页版：BYOK + 无用户体系。

架构（2026-11-29 Fred 定）：
- 用户自带 key（BYOK）：LLM/Embedding 按请求用浏览器传来的配置现造客户端，用完即弃、不落盘不落日志
- 无用户体系：浏览器 localStorage 生成匿名 memory_id 作记忆命名空间，后台数据按它隔离
- 记忆 fetch 走后台（向量召回/落库/画像/关系），生成调用按用户配置计费
- 测试期 DEMO_MODE=1 会把 .env 的 go 测试配置下发给浏览器（本地免填）；公网前必须 DEMO_MODE=0
- 长任务（还原）走后台线程 + 轮询；会话原文在内存（重启即清，长期记忆不受影响）
跑法：.venv/bin/uvicorn webapp:app --port 8800  →  http://localhost:8800
"""

import hashlib
import io
import json
import logging
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import embed, llm, memory, vectors
from core.config import DEMO_MODE, EmbedConfig, LlmConfig
from core.restore import run_restore
from core.session import ChatSession
from core import import_deepseek

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="拾荒", version="0.2.0")
app.mount("/vendor", StaticFiles(directory=STATIC / "vendor"), name="vendor")

# qdrant local 全进程一个客户端；多用户靠 memory_id payload 过滤
QDRANT = vectors.make_client()
vectors.ensure_collection(QDRANT)

DEMO_MEMORY_ID = "restore-genrp"  # 沈聿演示世界（随仓预载的数据命名空间）
MAX_UPLOAD_MB = 50

# (memory_id, session_id, cfg_hash) → 会话；配置变更即换新会话
SESSIONS: dict[tuple[str, str, str], ChatSession] = {}
MAX_SESSIONS = 200

# 还原后台任务
JOBS: dict[str, dict] = {}
POOL = ThreadPoolExecutor(max_workers=2)


# ---------- 配置 ----------


class LlmCfgIn(BaseModel):
    base_url: str
    model: str
    api_key: str
    temperature: float = 0.8


class EmbedCfgIn(BaseModel):
    base_url: str
    model: str
    api_key: str
    dims: int = 1024


class ConfigIn(BaseModel):
    llm: LlmCfgIn
    embed: EmbedCfgIn


def _llm_cfg(c: LlmCfgIn) -> LlmConfig:
    return LlmConfig(api_key=c.api_key, base_url=c.base_url,
                     model=c.model, temperature=c.temperature)


def _embed_cfg(c: EmbedCfgIn) -> EmbedConfig:
    return EmbedConfig(api_key=c.api_key, base_url=c.base_url,
                       model=c.model, dims=c.dims)


def _cfg_hash(c: ConfigIn) -> str:
    return hashlib.sha1(c.model_dump_json().encode()).hexdigest()[:12]


def _session_for(inp, config: ConfigIn) -> ChatSession:
    if not config.llm.api_key or not config.embed.api_key:
        raise HTTPException(400, "模型配置缺 Key：到「设置」里填好再聊")
    key = (inp.memory_id, inp.session_id, _cfg_hash(config))
    session = SESSIONS.get(key)
    if session is None:
        if len(SESSIONS) >= MAX_SESSIONS:
            SESSIONS.pop(next(iter(SESSIONS)))
        # 按请求配置构造客户端（BYOK 核心：key 不落盘）
        session = SESSIONS[key] = ChatSession(
            inp.memory_id,
            llm_client=llm.make_client(_llm_cfg(config.llm)),
            embed_client=embed.make_client(_embed_cfg(config.embed)),
            qdrant=QDRANT)
    return session


# ---------- 页面与默认配置 ----------


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/config/default")
def default_config():
    """测试期（DEMO_MODE=1）下发 .env 配置，浏览器存 localStorage 免填；公网设 0。"""
    out = {"demo_mode": DEMO_MODE, "demo_memory_id": DEMO_MEMORY_ID if DEMO_MODE else None,
           "llm": {"base_url": LlmConfig().base_url, "model": LlmConfig().model},
           "embed": {"base_url": EmbedConfig().base_url, "model": EmbedConfig().model,
                     "dims": EmbedConfig().dims}}
    if DEMO_MODE:
        out["llm"]["api_key"] = LlmConfig().api_key
        out["embed"]["api_key"] = EmbedConfig().api_key
    return out


# ---------- 导入解析 ----------


class ParseOut(BaseModel):
    parse_id: str
    sessions: list[dict]


PARSE_CACHE: dict[str, list[dict]] = {}  # parse_id → [{title, messages}]，进程内临时


def _sessions_from_zip(data: bytes) -> list[dict]:
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            if not name.endswith(".json") or "chat_sessions" not in name:
                continue
            try:
                s = _parse_member(zf.read(name))
            except (json.JSONDecodeError, OSError, ValueError):
                continue
            if s:
                out.append(s)
    return out


def _parse_member(data: bytes) -> dict | None:
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        f.write(data)
        tmp = Path(f.name)
    try:
        return import_deepseek.parse_official_session(tmp)
    finally:
        tmp.unlink(missing_ok=True)


@app.post("/api/import/parse")
async def import_parse(file: UploadFile | None = File(None), share_url: str | None = Form(None)):
    sessions: list[dict] = []
    if share_url:
        share_id = share_url.strip().rstrip("/").rsplit("/", 1)[-1]
        s = import_deepseek.fetch_share(share_id)
        if s:
            sessions = [s]
    elif file:
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"文件超过 {MAX_UPLOAD_MB}MB")
        name = (file.filename or "").lower()
        if name.endswith(".zip"):
            sessions = _sessions_from_zip(data)
        elif name.endswith(".json"):
            obj = json.loads(data.decode("utf-8", errors="replace"))
            if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                sessions = [{"title": obj.get("session_title") or name,
                             "messages": [m for m in obj["messages"]
                                          if isinstance(m, dict) and m.get("content")]}]
            elif isinstance(obj, list):  # 直接就是中间格式数组
                sessions = [{"title": name, "messages": [m for m in obj
                                                         if isinstance(m, dict) and m.get("content")]}]
        elif name.endswith(".csv"):
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
                f.write(data)
                tmp = Path(f.name)
            try:
                sessions = [{"title": name, "messages": import_deepseek.parse_old_csv(tmp)}]
            finally:
                tmp.unlink(missing_ok=True)
        else:
            raise HTTPException(400, "支持 .zip / .json / .csv 或分享链接")
    else:
        raise HTTPException(400, "缺少文件或分享链接")

    sessions = [s for s in sessions if s.get("messages")]
    if not sessions:
        raise HTTPException(400, "没解析到有内容的会话")
    sessions.sort(key=lambda s: -len(s["messages"]))
    parse_id = uuid.uuid4().hex[:12]
    PARSE_CACHE.clear()  # 只保留最近一次，防膨胀
    PARSE_CACHE[parse_id] = sessions
    return ParseOut(parse_id=parse_id,
                    sessions=[{"title": s["title"], "n": len(s["messages"])}
                              for s in sessions[:50]])


# ---------- 还原 ----------


class RestoreIn(BaseModel):
    config: ConfigIn
    memory_id: str = Field(min_length=8, max_length=64)
    parse_id: str
    session_idx: int = 0
    max_messages: int = Field(default=0, ge=0, le=2000)  # 0=全部


@app.post("/api/restore")
def restore(inp: RestoreIn):
    sessions = PARSE_CACHE.get(inp.parse_id)
    if not sessions:
        raise HTTPException(404, "解析结果过期，重新上传")
    idx = inp.session_idx if 0 <= inp.session_idx < len(sessions) else 0
    messages = sessions[idx]["messages"]
    if inp.max_messages:
        messages = messages[-inp.max_messages:]
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "done": 0, "total": 0, "result": None, "error": None}

    def _work():
        try:
            def _progress(done, total):
                JOBS[job_id].update(done=done, total=total)
            result = run_restore(QDRANT, inp.memory_id, messages,
                                 llm_cfg=_llm_cfg(inp.config.llm),
                                 embed_cfg=_embed_cfg(inp.config.embed),
                                 progress=_progress)
            JOBS[job_id].update(status="done", result=result)
        except Exception as e:
            log.exception("还原失败")
            JOBS[job_id].update(status="error", error=str(e))

    POOL.submit(_work)
    return {"job_id": job_id}


@app.get("/api/restore/status/{job_id}")
def restore_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return job


# ---------- 世界设定（人格卡手写/编辑） ----------


class ProfileIn(BaseModel):
    memory_id: str = Field(min_length=8, max_length=64)
    persona_name: str = Field(default="", max_length=24)
    persona_card: str = Field(default="", max_length=4000)


@app.get("/api/world/profile")
def world_profile(memory_id: str):
    p = memory.load_profile(memory_id)
    return {"memory_id": memory_id, "persona_name": p.get("persona_name") or "",
            "persona_card": p.get("persona_card") or "",
            "stable_facts": p.get("stable_facts", [])}


@app.post("/api/world/profile")
def world_set_profile(inp: ProfileIn):
    if inp.memory_id == DEMO_MEMORY_ID:
        raise HTTPException(403, "演示世界不可修改，换个自己的世界玩")
    p = memory.load_profile(inp.memory_id)
    p["persona_card"] = inp.persona_card.strip()
    if inp.persona_name.strip():
        p["persona_name"] = inp.persona_name.strip()
    memory.save_profile(inp.memory_id, p)
    return {"ok": True, "persona_name": p.get("persona_name")}


# ---------- 聊天 ----------


class ChatIn(BaseModel):
    memory_id: str = Field(min_length=8, max_length=64)
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=1000)
    config: ConfigIn


@app.post("/api/chat/stream")
def chat_stream(inp: ChatIn):
    session = _session_for(inp, inp.config)

    def gen():
        try:
            for ev in session.stream(inp.message):
                yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:
            log.exception("chat stream 失败 memory=%s", inp.memory_id)
            yield f"event: error\ndata: {json.dumps({'detail': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store",
                                      "X-Accel-Buffering": "no"})
