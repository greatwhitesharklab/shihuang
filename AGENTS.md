# 拾荒 — 工程约定

角色迁移与长期记忆的最小实现：LLM 只负责生成，**状态全部外置**——三层记忆（画像 JSON / 情景记忆向量库 / 关系状态 JSON + EMA）+ 模式化语气控制。

## 跑法

```bash
cp .env.example .env    # 填 LLM_API_KEY 与 DASHSCOPE_API_KEY
uv venv .venv
uv pip install --python .venv/bin/python openai qdrant-client python-dotenv pydantic fastapi uvicorn python-multipart
.venv/bin/python app.py [user_id]                  # CLI 聊天
.venv/bin/uvicorn webapp:app --port 8800           # 网页版 → http://localhost:8800
.venv/bin/python -m unittest discover -s tests -q  # 52 个单测（假 client，零 API 消耗）
```

## Web 约束

- **BYOK + 无用户体系**：用户 key 存浏览器 localStorage、每请求随请求发送、服务器不落盘不落日志；记忆按浏览器匿名 `memory_id` 隔离。
- **无鉴权**：仅适合自用或小范围演示，不是多租户服务。原文历史在内存（重启即清，长期记忆不受影响）。
- 主回复 SSE 流式，记忆写入链在回复攒完后执行；写入失败不挡聊天。
- `DEMO_MODE` 默认关闭。开启后 `/api/config/default` 会把 `.env` 的 key 下发给浏览器——只在自己的机器上测试时用。

## 布局

```
core/
├── config.py          # 参数集中（模型/权重/EMA/触发阈值），环境变量驱动
├── llm.py             # chat()/chat_stream() 主回复；extract()/extract_with_moments() 抽取（校验失败喂回重试）
├── embed.py           # 百炼 v4 封装：≤10 条自动切批 + 退避重试
├── vectors.py         # Qdrant 本地模式：单集合多租户（user_id payload 过滤），确定性 id 去重
├── memory.py          # 召回重排 / 写入 / 画像合并(LLM 改写) / 关系状态 EMA
├── persona.py         # 默认角色卡 + (emotion,need)→mode 映射 + system prompt 渲染
├── consolidate.py     # 人格巩固：旧卡为锚合并改写（聊天长设定）
├── restore.py         # 导入还原管线：分块抽取 → 落库 → 人格卡
├── import_deepseek.py # 官方 JSON / 旧 CSV / share 链接 → 中间格式
└── session.py         # ChatSession：一轮完整链路，CLI 与网页共用
app.py                 # CLI 入口
webapp.py              # FastAPI：GET / 单页；POST /api/chat/stream（SSE）；
                       #   /api/import/parse → /api/restore（后台任务）→ /api/restore/status；
                       #   /api/world/profile GET/POST；/api/config/default
static/                # 单页前端（对话/还原/设置三视图）
static/vendor/         # Deep Chat 2.5.1 bundle（MIT，自托管）
tests/  experiments/
```

调用流：`用户消息 → 召回(向量+重要度+时间重排 top10) → persona.render(人格卡+画像+关系+记忆+模式) → chat_stream() → 回复 → extract_with_moments()（强度≥4 的窗口补金句专项二遍）→ remember()+merge_profile()+update_relationship() → 人格巩固（无卡首轮后立即，此后每 10 轮）`

## 定稿参数

- **LLM**：任意 OpenAI 兼容端点。
- **Embedding**：阿里云百炼 compatible-mode，`text-embedding-v4`，dims=1024，批量≤10。
- **检索**：Qdrant 本地模式；重排 = 0.6×向量 + 0.25×重要度 + 0.15×时间（半衰期 14 天）；注入 top 10，候选 20。
- **moments（原话金句）**：facts 第四类 `moment` = 一字不改原话 + 谁对谁说 + 什么场合；双写 = Qdrant（按问召回）+ `relationship.moments`（常驻【共同记忆】段，上限 `max_moments=8`，超限丢最旧）；情绪强度 ≥ `moment_resweep_intensity`(4) 的窗口由 `extract_with_moments()` 补一轮专项抽取，失败降级为空不挡主链路。
- **人格巩固**：`consolidate_every_turns=10`；旧卡为锚，未被新证据推翻的内容保留，用户对角色的明确设定要求必须吸收。
- **关系状态**：EMA α=0.15，intimacy 初值 30/100，单轮 delta∈[-2,2]；剧烈事件走 mood_note 不动基线。
- **记忆 id**：`uuid5(user_id:content)` 确定性去重，重复抽取覆盖不堆积。

## 评测

```bash
.venv/bin/python experiments/xhs_daily_eval.py        # 日常场景回归
.venv/bin/python experiments/xhs_dialog_eval.py       # 对话场景
.venv/bin/python experiments/novel_eval.py            # 小说场景（何以笙箫默）
.venv/bin/python experiments/modern_novel_eval.py     # 现代网文场景（难哄）
.venv/bin/python experiments/restore_eval.py [hist.json] [user]  # 角色还原评测（导入历史→人格卡+记忆→探针）
.venv/bin/python experiments/gen_rp_history.py --out data/import/gen_rp.json    # 合成 RP 历史（19 真值埋点；scene_valid 防退化场景）
```

已达到：日常/小说场景专名 6/6~9/9、探针 4/5~5/5；合成 RP 历史（gen_rp v2，227 条/60 天）→ 人格卡满分、首句风格还原、探针 8/8。

已知问题：open_thread 跨轮语义重复、同主体记忆 embedding 碰撞（top10 缓解未根治）、kind 边界偏 profile、单遍抽取对低频金句不稳定（靠专项二遍兜底）。

## 导入器

```bash
.venv/bin/python -m core.import_deepseek list --dir data/samples/official        # 列会话
.venv/bin/python -m core.import_deepseek import --dir data/samples/official \
    --largest --last 60 --out data/import/x.json                                 # 官方 JSON→中间格式
.venv/bin/python -m core.import_deepseek import --csv data/samples/old/chat.csv --out data/import/o.json
.venv/bin/python -m core.import_deepseek import --share 'https://chat.deepseek.com/share/<id>' \
    --out data/import/s.json                                                     # 分享链接
```

- 官方导出（`export_format_version` 3）：`chat_sessions/<uuid>.json`，消息由 `fragments` 组成；中间格式只取 `REQUEST` / `RESPONSE`，`THINK` / `TOOL_*` / `FILE` 等视为噪声跳过。
- share 通道：`GET /api/v0/share/content?share_id=`，公开免登录（2026-11 实测），schema 同官方导出但 `inserted_at` 为 epoch 浮点。
- 该接口是内部接口，可能变更/限流；**只解析用户主动提供的单条链接**，不做登录、批量抓取或绕过；被限制时回退 ZIP。

## 前端（Deep Chat 2.5.1）踩坑

- 组件样式（`chatStyle` / `messageStyles` / `avatars` / `textInput` / `inputAreaStyle`）必须在元素**插入 DOM 之前**以 JSON attribute 挂好；升级后再 `setAttribute` 或直接 property 赋值都不生效。
- `messageStyles` 这版只认 `default.shared.bubble`，`user` / `ai` 分键无效 → 两侧气泡同色，靠方位 + AI 头像区分。色值用字面量，CSS 变量不生效。
- 输入框、发送键、滚动条用 `auxiliaryStyle` 注入 CSS。
- handler 模式要流式必须 `connect: { stream: true, handler }`；`onResponse({text})` 是**追加**语义，只发增量；`onOpen()` 在流开始时调用，否则首个 chunk 被吞。
- 组件没有排队语义：流式中按 Enter 会被吞、文字卡在输入框 → 回复期间锁 `contenteditable`。
- 主题：`applyTheme()` 双调色板跟随系统深浅色。

## 纪律

- `.env`（密钥）、`data/`（qdrant 库与用户 JSON）不入库。
- 定稿参数变动同步改本文件。
