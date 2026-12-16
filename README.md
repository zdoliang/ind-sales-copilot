# 🤖 Ind Sales Copilot — 抖音销售智能回复助手

> **六引擎协同**: BM25 精准匹配 + ES kNN 向量语义 + Jina Embedding/Rerank + Tavily 新闻搜索 + DeepSeek LLM 生成 + 每人独立对话历史

一个 Chrome 浏览器扩展 + 本地 Python 服务器的组合，用于**自动回复抖音网页版的私信消息**，帮助卖家高效处理客户咨询。

---

## ✨ 特性

- 🎯 **智能消息路由** — 关键词快速分诊 + LLM 精确分类，业务/新闻/闲聊自动分流
- 📚 **多引擎检索** — BM25 关键词 + ES kNN 向量 + Jina Rerank 精排，精准匹配知识库
- 📰 **新闻实时搜索** — Tavily API 接入，时事/热点问题自动联网搜索
- 💬 **对话历史记忆** — 每人独立上下文，多轮对话连贯自然
- 🔄 **优雅降级** — ES 不可用 → 内存向量 → 本地 BM25，多层兜底
- 🛡️ **敏感词拦截** — 黑名单过滤 + 转人工机制
- 📱 **非文本消息处理** — 图片/语音/视频自动转人工并通知
- 🔔 **多标签页单实例锁** — 避免重复回复
- 📊 **运维接口** — 知识库管理、状态监控、未命中回流日志

---

## 🏗️ 架构

```
用户 A 在抖音发消息
        ↓
Chrome 扩展 (content.js) 扫描聊天页面的 DOM
        ↓
找到"对方发的、未回复过的"消息文本
        ↓
发送 HTTP POST 到本地服务器 http://localhost:8000/ask
        ↓
服务器 (server.py) 六引擎协同处理:
  ┌─────────────────────────────────────────────────────┐
  │  ① 敏感词检查 → 命中拦截                              │
  │  ② 智能路由 → 判断类型 (业务/新闻/闲聊)                 │
  │  ③ 知识库检索 → BM25 + ES kNN + Jina Rerank 精排       │
  │  ④ Tavily 新闻搜索 (新闻类)                          │
  │  ⑤ LLM 生成自然回复                                   │
  │  ⑥ 存储对话历史                                       │
  └─────────────────────────────────────────────────────┘
        ↓
返回回复文本给扩展
        ↓
扩展把回复填入输入框 → 自动发送
```

### 六引擎职责

| 引擎 | 角色 | 优点 |
|------|------|------|
| **BM25** | 关键词精准匹配 | 精确命中业务关键词，不会跑偏 |
| **ES kNN (dense_vector)** | 向量语义搜索 | 理解同义词/近义词，找语义相近 |
| **Jina Embedding v3** | 向量编码 | dim=1024，中英双语理解强 |
| **Jina Rerank v3** | Cross-Encoder 精排 | 逐对计算 query-document 相关度，精度最高 |
| **Tavily** | 实时新闻搜索 | 新闻类问题自动联网获取最新信息 |
| **DeepSeek LLM** | 语义理解 + 生成 | 自然口语化，上下文连贯 |

### 降级链路

```
ES kNN + BM25 + Rerank 正常 → 混合搜索 + 精排
    ↓ ES 异常
内存向量 + BM25 + Rerank → 无 ES 仍可运行
    ↓ Jina 不可用
本地 BM25 降级 → 纯关键词匹配
    ↓ 仍无匹配
LLM 直接生成（参考历史） → 兜底回复
```

---

## 📦 项目结构

```
ind-sales-copilot/
├── extension/                    ← Chrome 扩展（浏览器端）
│   ├── manifest.json             ← 扩展配置 (Manifest V3)
│   ├── content.js                ← 自动读取消息、调用 API、填入回复
│   ├── popup.html                ← 弹窗界面
│   ├── popup.js                  ← 弹窗交互逻辑
│   └── icon.png                  ← 扩展图标
│
├── server/                       ← 本地后端服务
│   ├── server.py                 ← 主程序：FastAPI + 六引擎协同
│   ├── main.py                   ← 旧版本（可忽略）
│   ├── requirements.txt          ← Python 依赖
│   ├── .env                      ← ⚠️ 密钥配置（不要提交到 Git）
│   ├── .env.example              ← 配置模板
│   ├── knowledge_base.json       ← 知识库（问答对，可自行修改）
│   ├── sensitive_words.json      ← 敏感词黑名单
│   └── eval/                     ← 评估脚本
│
├── .gitignore                    ← Git 忽略规则
└── README.md                     ← 本文档
```

---

## 🚀 快速开始

### 前置条件

- Python 3.11+
- [Elasticsearch 9.x](https://www.elastic.co/downloads/elasticsearch) (可选，ES 不可用时自动降级)
- Chrome 浏览器

### 1️⃣ 克隆仓库

```bash
git clone https://github.com/Zdoliang/ind-sales-copilot.git
cd ind-sales-copilot
```

### 2️⃣ 创建虚拟环境 & 安装依赖

```bash
cd server
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

### 3️⃣ 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key 和密码
```

必需的密钥：
- `LLM_API_KEY` — 大模型 API Key
- `ES_PASSWORD` — Elasticsearch 密码（ES 可选）
- `JINA_API_KEY` — Jina AI Key（用于向量编码和精排）

可选：
- `TAVILY_API_KEY` — 不填则跳过新闻搜索

### 4️⃣ 启动 Elasticsearch（可选）

```bash
# 方式一：Docker
docker run -d --name es9 -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  docker.elastic.co/elasticsearch/elasticsearch:9.x

# 方式二：本地安装后启动
elasticsearch
```

> 💡 **不装 ES 也能用** — 缺少 ES 时系统会自动使用内存向量 + 本地 BM25 降级运行。

### 5️⃣ 启动服务器

```bash
python server.py
```

启动成功后会看到：

```
╔══════════════════════════════════════════════════════════════╗
║         抖音销售 Copilot - LLM + ES + BM25 + Rerank          ║
╠══════════════════════════════════════════════════════════════╣
║  地址:   http://localhost:8000                               ║
║  LLM:    ✅ deepseek-v4-pro                                  ║
║  ES:     ✅ 已连接 (ES 9.x + dense_vector)                   ║
║  编码:   ✅ Jina Embeddings v3 (dim=1024)                    ║
║  精排:   ✅ Jina Reranker v3                                  ║
║  历史:   每用户 6 轮 | 1800s 超时                            ║
║  知识库: 40 条 (本地JSON + ES向量索引)                       ║
╚══════════════════════════════════════════════════════════════╝
```

### 6️⃣ 加载 Chrome 扩展

1. 打开 Chrome → 地址栏输入 `chrome://extensions/`
2. 开启右上角 **"开发者模式"**
3. 点击 **"加载已解压的扩展程序"**
4. 选择项目的 `extension/` 文件夹

### 7️⃣ 开始自动回复

1. 登录抖音网页版 → 进入消息列表
2. 点击浏览器工具栏的扩展图标
3. 拨动开关开启 **自动回复**
4. 当有人发来消息时，系统自动检索知识库 → LLM 生成 → 填入回复框

---

## 🧪 API 测试

### 测试回复

```bash
# 模拟用户发消息
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"message": "你好", "user_id": "test_user"}'

# 返回示例：
# {
#   "reply": "你好呀！欢迎来看看，有什么可以帮你的吗？",
#   "engine": "bm25",
#   "confidence": 0.95,
#   "handoff": false
# }

# 测试业务咨询（走 BM25 + LLM）
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"message": "这个多少钱？包邮吗？", "user_id": "test_user"}'

# 测试健康状态
curl http://localhost:8000/health
```

### 知识库管理

```bash
# 查看所有条目
curl http://localhost:8000/kb/list

# 获取状态统计
curl http://localhost:8000/stats

# 添加单条问答
curl -X POST http://localhost:8000/kb/add \
  -H "Content-Type: application/json" \
  -d '{"question": "什么时候发货", "answer": "48小时内发货哦～"}'

# 批量添加
curl -X POST http://localhost:8000/kb/batch \
  -H "Content-Type: application/json" \
  -d '[{"question": "能退货吗", "answer": "7天无理由退换"}]'

# 热重载（修改 knowledge_base.json 后调用）
curl -X POST http://localhost:8000/reload

# 重建 ES 向量索引（知识库修改后必做）
curl -X POST http://localhost:8000/es/reindex
```

### 运维接口

```bash
# ES 信息
curl http://localhost:8000/es/info

# 综合统计
curl http://localhost:8000/stats

# 待人工处理列表
curl http://localhost:8000/pending

# 标记某会话为已处理
curl -X POST "http://localhost:8000/pending/resolve?user_id=test_user"

# 未命中问题排行（运营参考）
curl http://localhost:8000/miss/top
```

### 对话历史

```bash
# 查看某用户的对话历史
curl http://localhost:8000/history/test_user

# 手动清空历史
curl -X POST http://localhost:8000/history/test_user/clear
```

---

## 📝 知识库配置

### 编辑知识库文件

`server/knowledge_base.json` 格式：

```json
{
  "qa_pairs": [
    {"question": "多少钱", "answer": "价格非常实惠，私信我给您发详细报价单～"},
    {"question": "有货吗", "answer": "有的，库存充足，随时可以下单。"}
  ]
}
```

> 💡 **最佳实践**：
> - 每类问题写 2-3 个不同问法（"多少钱"、"价格多少"、"怎么卖"）
> - 答案控制在 10-50 字，LLM 会基于知识库重新组织语言
> - 修改后调用 `POST /reload` 热重载，再调用 `POST /es/reindex` 更新向量索引

### 敏感词黑名单

`server/sensitive_words.json` 是一个简单的字符串数组：

```json
["违禁词1", "违禁词2"]
```

可通过 API 管理：
```bash
# 查看
curl http://localhost:8000/sensitive/list

# 添加
curl -X POST http://localhost:8000/sensitive/add \
  -H "Content-Type: application/json" \
  -d '{"word": "新词"}'

# 删除
curl -X POST http://localhost:8000/sensitive/remove \
  -H "Content-Type: application/json" \
  -d '{"word": "新词"}'
```

---

## ⚙️ 配置参数

全部在 `server/.env` 中配置：

| 变量 | 说明 | 默认值 | 必需 |
|------|------|--------|------|
| `LLM_API_KEY` | 大模型 API Key | — | ✅ |
| `LLM_BASE_URL` | OpenAI 兼容接口地址 | `https://api.supxh.xin/v1` | |
| `LLM_MODEL` | 主模型名称 | `deepseek-v4-pro` | |
| `LLM_MODEL_ROUTER` | 轻量路由模型 | `deepseek-v4-flash` | |
| `LLM_TIMEOUT` | API 超时（秒） | `30` | |
| `ES_HOST` | ES 地址 | `https://127.0.0.1:9200` | |
| `ES_USER` | ES 用户名 | `elastic` | |
| `ES_PASSWORD` | ES 密码 | — | ES 启用时必需 |
| `JINA_API_KEY` | Jina AI Key | — | ✅ |
| `TAVILY_API_KEY` | Tavily 新闻搜索 Key | — | 可选 |
| `ES_KNN_BOOST` | 向量搜索权重 | `0.6` | |
| `ES_BM25_BOOST` | BM25 权重 | `0.4` | |
| `MAX_HISTORY` | 每用户保留轮数 | `6` | |
| `MAX_HISTORY_AGE` | 历史超时（秒） | `1800` | |
| `RERANK_ENABLED` | 精排开关 | `true` | |
| `PORT` | 服务器端口 | `8000` | |

更多参数详见 `.env.example`。

---

## 🛠️ 技术栈

- **后端**: Python 3.11+ / FastAPI / Uvicorn
- **向量搜索**: Elasticsearch 9.x (dense_vector + kNN)
- **向量编码**: Jina Embeddings v3 (dim=1024)
- **精排**: Jina Reranker v3 (Cross-Encoder)
- **LLM**: DeepSeek (通过 OpenAI 兼容接口)
- **新闻搜索**: Tavily API
- **前端**: Chrome Extension (Manifest V3) / Vanilla JS
- **降级**: Okapi BM25 (纯 Python 实现)

---

## 🔀 Git 分支策略

- **`main`** — 稳定的发布版本，生产可用
- **`DEV`** — 开发分支，新功能在此开发测试后合并到 main

```bash
git checkout DEV     # 开发
# ... 开发工作 ...
git checkout main    # 发布
git merge DEV
git tag v1.x.x
git push origin main --tags
```

---

## ⚠️ 注意事项

1. **抖音 DOM 可能变化** — Chrome 扩展依赖 DOM class 名，抖音改版后可能失效。如果扩展停止工作，打开扩展弹窗看是否显示"连续扫不到消息"告警
2. **不要提交密钥** — `.env` 文件已在 `.gitignore` 中，确保不会被提交
3. **ES 可选** — 没有 ES 系统也能跑，只是检索能力降级
4. **仅用于合法用途** — 请遵守抖音平台规则和当地法律法规

---

## 📄 License

MIT License

---

## 🤝 贡献

欢迎 Issue 和 Pull Request！
