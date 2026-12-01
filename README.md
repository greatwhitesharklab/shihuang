# 拾荒

把聊天记录变成还「记得你」的角色。导入 DeepSeek 历史对话，自动还原出角色的人格、三层记忆和说过的原话，然后接着聊；也可以什么都不导入，聊着聊着让设定自己长出来。

自带 Key（BYOK）、无账号体系、本地优先：Key 只存在你自己的浏览器里，记忆数据按匿名 ID 隔离。

## 能做什么

- **导入还原**：上传 DeepSeek 官方导出（ZIP / 单会话 JSON / 旧版 CSV）或粘贴一条分享链接 → 自动抽取人格卡与记忆 → 直接开聊。
- **聊天长设定**：不写任何设定，直接说「演一个毒舌的哥哥」。首轮后自动长出人格卡，之后每 10 轮巩固一次；聊天中改口（「以后叫我 X」）也会被吸收。
- **手写人格卡**：熟悉角色卡写法的话，可以直接写、直接改。
- **世界**：每个角色/每段关系是一个独立的记忆空间，互不串味，可随时切换。

## 世界与角色的构建机制

**世界 = 一个 `memory_id` 命名空间；角色 = 该空间下的三份数据 + 一段人格卡。**

| 数据 | 存放 | 内容 |
|---|---|---|
| 人格卡 + 稳定事实 | `profile.json` | 角色是谁、怎么说话、禁忌；用户的稳定事实与对角色的设定要求 |
| 关系状态 | `relationship.json` | 亲密度、心情、未完结话题、你们的梗、原话金句（上限 8 条） |
| 情景记忆 | Qdrant 向量库 | 事件 / 情感 / 原话时刻，按问召回 |

每轮对话把这三份组装进 system prompt：卡决定「他是谁」，向量库 + 金句决定「他记得什么」，关系文件决定「你们到哪一步了」。

三条构建路径最终都汇到同一个 `profile.json`：卡是锚，聊天是生长，手写是精修。

一轮对话的循环（`core/session.py`）：召回 top10 记忆 → 组装 prompt → 流式回复 → 抽取写入 → 到点巩固人格卡。

尚未实现：世界观层（世界书 / 规则约束）、多角色同台、多世界自动拆分。

## 快速开始

```bash
cp .env.example .env          # 填一把对话模型的 key + 一把 embedding 的 key
uv venv .venv && uv pip install --python .venv/bin/python \
    openai qdrant-client python-dotenv pydantic fastapi uvicorn python-multipart
.venv/bin/uvicorn webapp:app --port 8800     # → http://localhost:8800
.venv/bin/python -m unittest discover -s tests -q   # 52 个单测，假 client，零 API 消耗
```

对话模型用任意 OpenAI 兼容端点即可（DeepSeek 官方等）；Embedding 目前用阿里云百炼 `text-embedding-v4`。

关于 `DEMO_MODE`：默认关闭，访客在网页「设置」页填自己的 Key，只存其浏览器 localStorage，每次请求随请求发送、服务器不落盘。只有在自己机器上测试时才建议在 `.env` 里设 `DEMO_MODE=1`（会把 `.env` 的 key 下发给浏览器，省得手填）。**对外可达的部署不要开。**

## 目录

```
core/
├── llm.py              chat() / chat_stream() 主回复；extract_with_moments() 记忆抽取
├── memory.py           召回重排、写入、画像合并、关系状态 EMA
├── persona.py          system prompt 渲染 + 模式映射
├── consolidate.py      人格巩固（聊天长设定，旧卡为锚）
├── restore.py          导入还原管线
├── import_deepseek.py  三种导入通道的解析
├── vectors.py          Qdrant 本地模式，单集合多租户
├── embed.py            百炼 embedding 封装
├── session.py          一轮对话的完整链路
└── config.py           参数集中
webapp.py               FastAPI：页面 + SSE 聊天 + 导入/还原 + 世界设定
app.py                  CLI
static/                 单页前端（Deep Chat web component，bundle 自托管于 static/vendor/）
tests/  experiments/
```

详细约定、定稿参数与已知取舍见 [AGENTS.md](AGENTS.md)。

## 已知取舍

- 聊天区用 [Deep Chat](https://deepchat.dev) 2.5.1（MIT）。这版 `messageStyles` 只认 `default.shared.bubble`，所以两侧气泡同色，靠方位和头像区分；组件样式必须在元素插入 DOM 之前以 attribute 挂好。
- 回复进行中输入框是锁住的（组件没有排队语义，否则文字会卡在输入框里）。
- 无鉴权、无账号：适合自用或小范围演示，不是多租户服务。
- 记忆 id 用内容哈希去重，所以同一条内容重复抽取会覆盖而不是堆积。

## License

MIT
