"""
抖音自动回复助手 - LLM + ES向量数据库 + BM25 + Tavily 搜索
========================================================
架构:
  用户消息 → BM25搜索 → 精准匹配返回答案
                      → 未精准匹配 → 新闻检测 → Tavily搜索 → LLM生成
                                   → 非新闻 → Jina向量 + LLM生成

五引擎协同:
  1. BM25 精准匹配      — 关键词精准匹配，直接返回
  2. Tavily 新闻搜索    — 新闻相关问题，实时搜索
  3. Elasticsearch kNN  — 向量语义搜索（Jina Embedding 编码）
  4. Elasticsearch BM25 — 关键词匹配
  5. LLM (DeepSeek-v4)  — 自然语言生成
  6. 对话历史           — 每人独立上下文

降级链路: BM25精准 → Tavily新闻 → LLM生成 → 兜底回复
"""

import json, math, os, re, time, asyncio, hashlib
import numpy as np
import httpx
from typing import Optional
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv
from openai import AsyncOpenAI
from elasticsearch import AsyncElasticsearch, BadRequestError, NotFoundError

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv(Path(__file__).parent / ".env")

# ============================================================
# 配置
# ============================================================
BASE_DIR = Path(__file__).parent
KNOWLEDGE_FILE = BASE_DIR / "knowledge_base.json"
ES_INDEX_KB = "douyin_knowledge"   # 知识库向量索引名

# ---- LLM ----
LLM_API_KEY  = os.getenv("LLM_API_KEY",  "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.supxh.xin/v1")
LLM_MODEL    = os.getenv("LLM_MODEL",    "deepseek-v4-pro")
LLM_MODEL_ROUTER = os.getenv("LLM_MODEL_ROUTER", "deepseek-v4-flash")
LLM_TIMEOUT  = int(os.getenv("LLM_TIMEOUT", "30"))

# ---- Elasticsearch ----
ES_HOST      = os.getenv("ES_HOST",      "https://127.0.0.1:9200")
ES_USER      = os.getenv("ES_USER",      "elastic")
ES_PASSWORD  = os.getenv("ES_PASSWORD",  "")
ES_USE_SSL   = os.getenv("ES_USE_SSL",   "true").lower() == "true"

# ---- Jina Embedding ----
JINA_API_KEY = os.getenv("JINA_API_KEY", "")
JINA_API_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL   = "jina-embeddings-v3"
EMBED_DIM    = 1024  # jina-embeddings-v3 维度

# ---- Tavily 新闻搜索 ----
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_API_URL = "https://api.tavily.com/search"

# ---- BM25 + ES 搜索 ----
ES_BM25_BOOST = float(os.getenv("ES_BM25_BOOST", "0.4"))   # BM25 权重
ES_KNN_BOOST  = float(os.getenv("ES_KNN_BOOST", "0.6"))    # 向量权重
ES_KNN_K      = int(os.getenv("ES_KNN_K", "10"))            # 候选数
ES_SEARCH_K   = int(os.getenv("ES_SEARCH_K", "10"))         # 返回条数

# ---- 本地 BM25 降级 ----
BM25_K1       = float(os.getenv("BM25_K1", "1.5"))
BM25_B        = float(os.getenv("BM25_B", "0.75"))
BM25_FALLBACK_TOP_K = int(os.getenv("BM25_FALLBACK_TOP_K", "5"))

# ---- 敏感词黑名单 ----
SENSITIVE_WORDS_FILE = BASE_DIR / "sensitive_words.json"

# ---- 对话历史 ----
MAX_HISTORY      = int(os.getenv("MAX_HISTORY", "6"))
MAX_HISTORY_AGE  = int(os.getenv("MAX_HISTORY_AGE", "1800"))

# ---- Jina Rerank 精排（cross-encoder）----
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
RERANK_MODEL    = os.getenv("RERANK_MODEL", "jina-reranker-v3")
RERANK_ENABLED  = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_TOP_N    = int(os.getenv("RERANK_TOP_N", "5"))

# ---- 检索置信度阈值（双口径）----
# 有精分时用 rerank 相关度分（0~1）判口径；无精分时用余弦归一分（(cos+1)/2）
RETRIEVE_MIN_SCORE      = float(os.getenv("RETRIEVE_MIN_SCORE", "0.30"))   # rerank口径: 低于此分不进 LLM 上下文
KB_DIRECT_MIN_SCORE     = float(os.getenv("KB_DIRECT_MIN_SCORE", "0.60"))   # rerank口径: 高于此分才允许直接返回KB答案
SEMANTIC_MIN_KEEP       = float(os.getenv("SEMANTIC_MIN_KEEP", "0.62"))     # 无精排口径: 余弦归一分的保留线
SEMANTIC_DIRECT_MIN     = float(os.getenv("SEMANTIC_DIRECT_MIN", "0.78"))   # 无精排口径: 直接返回KB答案的门槛

# ---- 多轮查询改写 ----
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() == "true"

# ---- 纯本地 BM25 降级口径（无向量/无精排时最保守）----
BM25_DIRECT_MIN_SCORE = float(os.getenv("BM25_DIRECT_MIN_SCORE", "4.0"))
BM25_CONTEXT_MIN      = float(os.getenv("BM25_CONTEXT_MIN", "1.5"))

# ---- 非文本消息 / 转人工 ----
# 图片/语音/视频等无法（暂不）自动处理的消息类型，统一走礼貌话术并转人工
HUMAN_HANDOFF_TTL   = int(os.getenv("HUMAN_HANDOFF_TTL", "3600"))   # 转人工后 N 秒内该会话不再自动回复
PENDING_HUMAN_FILE  = BASE_DIR / "pending_human.json"
MISS_LOG_FILE       = BASE_DIR / "miss_queries.jsonl"
NONTEXT_PLACEHOLDERS = {
    "image": "[图片]", "voice": "[语音]", "video": "[视频]",
    "emoji": "[表情]", "sticker": "[表情]", "card": "[卡片]",
    "product": "[商品]", "location": "[位置]", "other": "[非文本消息]",
}
NONTEXT_KEYWORD_RE = re.compile(r"^\[?(图片|视频|语音|表情|动图|卡片|商品|链接|位置|名片)\]?$")


# ============================================================
# 转人工状态管理
# ============================================================
class HumanHandoff:
    """记录等待卖家亲自处理的会话；命中后该用户 TTL 内不再自动回复"""

    def __init__(self, file: Path, ttl: int):
        self.file = file
        self.ttl = ttl
        self.pending: dict[str, dict] = {}
        self._load()

    def _load(self):
        try:
            raw = json.loads(self.file.read_text(encoding="utf-8"))
            now = time.time()
            self.pending = {
                k: v for k, v in raw.items()
                if isinstance(v, dict) and now - v.get("ts", 0) < self.ttl
            }
            if self.pending:
                print(f"[转人工] 恢复 {len(self.pending)} 个待人工会话")
        except FileNotFoundError:
            self.pending = {}
        except Exception as e:
            print(f"[转人工] 状态文件损坏，已重置: {e}")
            self.pending = {}

    def _save(self):
        try:
            self.file.write_text(
                json.dumps(self.pending, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception as e:
            print(f"[转人工] 落盘失败: {e}")

    def mark(self, user_id: str, reason: str, snippet: str):
        self.pending[user_id] = {
            "reason": reason, "snippet": snippet[:100], "ts": time.time(),
        }
        self._save()
        print(f"[转人工] {user_id} ← {reason}: {snippet[:50]!r}")

    def is_waiting(self, user_id: str) -> bool:
        item = self.pending.get(user_id)
        if not item:
            return False
        if time.time() - item.get("ts", 0) > self.ttl:
            self.pending.pop(user_id, None)
            self._save()
            return False
        return True

    def resolve(self, user_id: str) -> bool:
        if self.pending.pop(user_id, None) is not None:
            self._save()
            print(f"[转人工] {user_id} 已解除（卖家介入或手动处理）")
            return True
        return False

    def list_pending(self) -> list[dict]:
        now = time.time()
        out = []
        for uid, item in list(self.pending.items()):
            age = now - item.get("ts", 0)
            if age < self.ttl:
                out.append({"user_id": uid, "reason": item.get("reason", ""),
                            "snippet": item.get("snippet", ""), "age_sec": int(age)})
        return sorted(out, key=lambda x: x["age_sec"])


# ============================================================
# 低置信未命中回流日志（供运营补充知识库）
# ============================================================
class MissLogger:
    def __init__(self, file: Path):
        self.file = file

    def log(self, user_id: str, message: str, engine: str,
            confidence: float, msg_type: str = "text"):
        try:
            rec = {
                "ts": round(time.time(), 3), "user_id": user_id,
                "type": msg_type, "query": message[:200],
                "engine": engine, "confidence": round(confidence, 3),
            }
            with self.file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[回流] 写入失败: {e}")

    def top_misses(self, limit: int = 50) -> list[dict]:
        """按查询文本聚合出现次数，返回最近的未命中问题"""
        try:
            lines = self.file.read_text(encoding="utf-8").splitlines()[-1000:]
        except FileNotFoundError:
            return []
        except Exception as e:
            print(f"[回流] 读取失败: {e}")
            return []
        agg: dict[str, dict] = {}
        for ln in lines:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            key = r.get("query", "").strip()
            if not key:
                continue
            a = agg.setdefault(key, {"query": key, "count": 0,
                                     "last_ts": 0, "types": set()})
            a["count"] += 1
            a["last_ts"] = max(a["last_ts"], r.get("ts", 0))
            a["types"].add(r.get("type", "text"))
        rows = sorted(agg.values(), key=lambda x: (-x["count"], -x["last_ts"]))
        for r in rows:
            r["types"] = sorted(r["types"])
        return rows[:limit]


handoff = HumanHandoff(PENDING_HUMAN_FILE, HUMAN_HANDOFF_TTL)
miss_logger = MissLogger(MISS_LOG_FILE)
heartbeat_state: dict[str, dict] = {}   # tab_id -> {ts, scanned, enabled, url}
# 选择器失效嫌疑：连续多轮 enabled 却扫到 0 条消息（抖音改版时典型症状）
ZERO_SCAN_ALERT_ROUNDS = int(os.getenv("ZERO_SCAN_ALERT_ROUNDS", "5"))
zero_scan_streak = 0


# ============================================================
# FastAPI
# ============================================================
app = FastAPI(title="抖音自动回复 - LLM + ES 向量 + BM25")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


# ============================================================
# Jina Embedding 客户端
# ============================================================
class JinaEmbedder:
    """调用 Jina Embeddings API 生成文本向量"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._ready = bool(api_key)

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """批量编码文本为向量"""
        if not self._ready:
            raise ValueError("JINA_API_KEY 未配置")

        import httpx
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                JINA_API_URL,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
                json={"model": JINA_MODEL, "input": texts, "normalized": True},
            )

        if resp.status_code != 200:
            print(f"[Jina] API Error {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()

        data = resp.json()
        embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
        return embeddings


class JinaReranker:
    """Jina cross-encoder 精排：query 与候选 QA 文档逐对算相关度，输出 0~1 分"""

    def __init__(self, api_key: str, model: str = None):
        self.api_key = api_key
        self.model = model or RERANK_MODEL
        self._ready = bool(api_key) and RERANK_ENABLED

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[tuple[int, float]]:
        """返回 [(原始下标, 相关度分), ...] 按分数降序；失败返回 []"""
        if not self._ready or not documents:
            return []
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(
                    JINA_RERANK_URL,
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json"},
                    json={"model": self.model, "query": query,
                          "documents": documents, "top_n": min(top_n, len(documents))},
                )
            if resp.status_code != 200:
                print(f"[精排] API {resp.status_code}: {resp.text[:150]}")
                return []
            return [(r["index"], float(r["relevance_score"]))
                    for r in resp.json().get("results", [])]
        except Exception as e:
            print(f"[精排] 调用失败: {e}")
            return []


# ============================================================
# Elasticsearch 向量数据库
# ============================================================
class ESVectorStore:
    """
    ES 向量存储
    - 存储 QA 对 + Jina 向量 (dense_vector, dims=1024, cosine)
    - 提供混合搜索: kNN 向量搜索 + BM25 全文搜索
    """

    # ES 索引映射
    MAPPING = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
            }
        },
        "mappings": {
            "properties": {
                "question": {"type": "text", "analyzer": "standard"},
                "answer":   {"type": "text", "analyzer": "standard"},
                "category": {"type": "keyword"},
                "question_vector": {
                    "type": "dense_vector",
                    "dims": EMBED_DIM,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
    }

    def __init__(self):
        self.client: Optional[AsyncElasticsearch] = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def connect(self):
        """连接 ES"""
        try:
            self.client = AsyncElasticsearch(
                ES_HOST,
                basic_auth=(ES_USER, ES_PASSWORD),
                verify_certs=False,
                ssl_show_warn=False,
                request_timeout=10,
                max_retries=2,
            )
            # 测试连接
            info = await self.client.info()
            print(f"[ES] 已连接: {info['version']['number']}")
            self._ready = True
        except Exception as e:
            print(f"[ES] 连接失败: {e}")
            self._ready = False

    async def ensure_index(self):
        """确保索引存在，不存在则创建"""
        if not self._ready:
            return False
        try:
            exists = await self.client.indices.exists(index=ES_INDEX_KB)
            if not exists:
                await self.client.indices.create(index=ES_INDEX_KB, body=self.MAPPING)
                print(f"[ES] 索引 '{ES_INDEX_KB}' 已创建")
            return True
        except BadRequestError as e:
            print(f"[ES] 索引错误: {e}")
            return False

    async def delete_index(self):
        """删除索引（重建用）"""
        if not self._ready:
            return
        try:
            await self.client.indices.delete(index=ES_INDEX_KB, ignore_unavailable=True)
            print(f"[ES] 索引 '{ES_INDEX_KB}' 已删除")
        except Exception as e:
            print(f"[ES] 删除索引失败: {e}")

    async def index_entry(self, entry: dict, vector: list[float], entry_id: Optional[str] = None) -> str:
        """索引一条问答"""
        if not self._ready:
            raise ConnectionError("ES 未连接")

        doc = {
            "question": entry["question"],
            "answer": entry["answer"],
            "category": entry.get("category", "general"),
            "question_vector": vector,
        }
        resp = await self.client.index(
            index=ES_INDEX_KB,
            id=entry_id,
            document=doc,
            refresh="wait_for",
        )
        return resp["_id"]

    async def bulk_index(self, entries: list[dict], embedder: JinaEmbedder,
                         progress_callback=None) -> tuple[int, int]:
        """批量索引知识库到 ES"""
        if not self._ready:
            return 0, 0

        # 先清空旧数据
        await self.client.delete_by_query(
            index=ES_INDEX_KB,
            body={"query": {"match_all": {}}},
            refresh=True,
            ignore_unavailable=True,
        )

        questions = [e["question"] for e in entries]
        if not questions:
            return 0, 0

        # 批量生成向量
        print(f"[ES] 正在编码 {len(questions)} 个问题...")
        try:
            vectors = await embedder.embed(questions)
        except Exception as e:
            print(f"[ES] 编码失败: {e}")
            return 0, 0

        # 批量写入
        success = 0
        for i, (entry, vec) in enumerate(zip(entries, vectors)):
            try:
                await self.client.index(
                    index=ES_INDEX_KB,
                    document={
                        "question": entry["question"],
                        "answer": entry["answer"],
                        "category": entry.get("category", "general"),
                        "question_vector": vec,
                    },
                )
                success += 1
            except Exception as e:
                print(f"[ES] 索引第 {i} 条失败: {e}")

        # 刷新
        await self.client.indices.refresh(index=ES_INDEX_KB)

        # 获取文档数
        count = await self.client.count(index=ES_INDEX_KB)
        print(f"[ES] 索引完成: {count['count']} 条")

        return success, count["count"]

    async def knn_search(self, query_vector: list[float], k: int) -> list[dict]:
        """
        kNN 向量搜索。
        ES cosine dense_vector 的 _score = (1 + cos_sim) / 2，天然归一在 0~1。
        Returns: [{"question":..., "answer":..., "sim": float}, ...]
        """
        response = await self.client.search(
            index=ES_INDEX_KB,
            knn={
                "field": "question_vector",
                "query_vector": query_vector,
                "k": k,
                "num_candidates": max(k * 10, 100),
            },
            _source=["question", "answer", "category"],
            size=k,
        )
        return [
            {"question": h["_source"]["question"],
             "answer": h["_source"]["answer"],
             "sim": float(h["_score"])}
            for h in response["hits"]["hits"]
        ]

    async def count(self) -> int:
        """ES 中的文档数"""
        if not self._ready:
            return 0
        try:
            resp = await self.client.count(index=ES_INDEX_KB)
            return resp["count"]
        except Exception:
            return 0

    async def close(self):
        if self.client:
            await self.client.close()


# ============================================================
# 本地 BM25 降级（ES 不可用时）
# ============================================================
class BM25:
    """Okapi BM25 算法 — 本地降级用"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[str] = []
        self.avgdl = 0.0
        self.N = 0
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.doc_terms: list[dict[str, int]] = []

    def fit(self, corpus: list[str]):
        self.corpus = corpus
        self.N = len(corpus)
        self.doc_terms = []
        self.df = defaultdict(int)
        total_len = 0
        for doc in corpus:
            terms = self._tokenize(doc)
            tf = defaultdict(int)
            for t in terms:
                tf[t] += 1
            self.doc_terms.append(dict(tf))
            for t in set(terms):
                self.df[t] += 1
            total_len += len(terms)
        self.avgdl = total_len / max(self.N, 1)
        for term, df in self.df.items():
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        query_terms = self._tokenize(query)
        if not query_terms or self.N == 0:
            return []
        scores = []
        for i in range(self.N):
            score = 0.0
            doc_len = sum(self.doc_terms[i].values())
            for qt in set(query_terms):
                if qt not in self.idf:
                    continue
                tf = self.doc_terms[i].get(qt, 0)
                idf = self.idf[qt]
                score += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl))
            scores.append((i, score))
        scores.sort(key=lambda x: -x[1])
        return [(i, s) for i, s in scores if s > 0][:top_k]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        text = text.lower().strip()
        text = re.sub(r'[^一-鿿\w]', ' ', text)
        tokens = []
        for part in text.split():
            if re.match(r'[一-鿿]+$', part):
                tokens.append(part)
                tokens.extend(part)
                for i in range(len(part) - 1):
                    tokens.append(part[i:i+2])
            else:
                tokens.append(part)
        return [t for t in tokens if len(t.strip()) > 0]


# ============================================================
# LLM 客户端
# ============================================================
class LLMClient:
    """OpenAI 兼容 API 客户端 — DeepSeek"""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 60):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self._ready = bool(api_key)

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 300) -> str:
        if not self._ready:
            raise ValueError("LLM 未配置")
        resp = await self.client.chat.completions.create(
            model=self.model, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()


# ============================================================
# Tavily 新闻搜索客户端
# ============================================================
class TavilyClient:
    """Tavily 实时新闻搜索客户端"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._ready = bool(api_key)

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def search(self, query: str, max_results: int = 5) -> list[dict]:
        """搜索新闻"""
        if not self._ready:
            return []

        import httpx
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    TAVILY_API_URL,
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json"},
                    json={"query": query, "max_results": max_results},
                )

            if resp.status_code != 200:
                print(f"[Tavily] API Error {resp.status_code}: {resp.text[:200]}")
                return []

            data = resp.json()
            results = data.get("results", [])
            print(f"[Tavily] 搜索 '{query}' → 找到 {len(results)} 条结果")
            return results
        except Exception as e:
            print(f"[Tavily] 搜索失败: {e}")
            return []


# ============================================================
# 对话历史管理
# ============================================================
class ConversationStore:
    """每人独立对话历史（内存存储）"""

    def __init__(self, max_rounds: int = 6, max_age: int = 1800):
        self.max_rounds = max_rounds
        self.max_age = max_age
        self._store: dict[str, list[dict]] = defaultdict(list)

    def add(self, user_id: str, role: str, content: str):
        now = time.time()
        self._store[user_id].append({"role": role, "content": content, "time": now})
        if len(self._store[user_id]) > self.max_rounds * 2:
            self._store[user_id] = self._store[user_id][-self.max_rounds * 2:]

    def get(self, user_id: str) -> list[dict]:
        now = time.time()
        records = self._store.get(user_id, [])
        if records and (now - records[-1]["time"]) > self.max_age:
            self.clear(user_id)
            return []
        return [{"role": r["role"], "content": r["content"]} for r in records]

    def clear(self, user_id: str):
        self._store.pop(user_id, None)

    def get_stats(self) -> dict:
        return {uid: len(msgs) for uid, msgs in self._store.items()}


# ============================================================
# 敏感词黑名单
# ============================================================
class SensitiveWordFilter:
    """
    敏感词黑名单过滤

    - 从 JSON 文件加载敏感词列表
    - 支持 contains 匹配（消息中只要出现即拦截）
    - 提供管理接口（增删查）
    """

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.words: list[str] = []
        self.load()

    def load(self):
        if not self.filepath.exists():
            print(f"[敏感词] 未找到 {self.filepath}，创建空列表")
            self.words = []
            self._save()
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                self.words = json.load(f)
            # 去重 + 排序
            self.words = sorted(set(w.strip() for w in self.words if w.strip()))
            print(f"[敏感词] 已加载 {len(self.words)} 条黑名单")
        except Exception as e:
            print(f"[敏感词] 加载失败: {e}")
            self.words = []

    def _save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.words, f, ensure_ascii=False, indent=2)

    def check(self, text: str) -> tuple[bool, str]:
        """
        检查消息是否包含敏感词

        Returns:
            (is_blocked, matched_word)
            is_blocked=True 表示命中黑名单，matched_word 是命中的敏感词
        """
        if not text or not self.words:
            return False, ""

        text_lower = text.lower()
        for word in self.words:
            if word.lower() in text_lower:
                return True, word
        return False, ""

    def add_word(self, word: str) -> bool:
        word = word.strip()
        if not word:
            return False
        if word not in self.words:
            self.words.append(word)
            self.words.sort()
            self._save()
            return True
        return False

    def remove_word(self, word: str) -> bool:
        word = word.strip()
        if word in self.words:
            self.words.remove(word)
            self._save()
            return True
        return False

    def get_words(self) -> list[str]:
        return self.words.copy()

    def get_stats(self) -> dict:
        return {"total": len(self.words)}


# ============================================================
# 知识库管理
# ============================================================
class KnowledgeBase:
    """
    统一知识库
    - 本地 JSON 持久化
    - 向量召回（ES 优先，ES 不可用时内存向量兜底）+ BM25 召回 → 融合 → cross-encoder 精排 → 阈值过滤
    - 本地 BM25 仅在向量完全不可用时作为降级来源
    """

    def __init__(self, filepath: Path, es: ESVectorStore, embedder: JinaEmbedder,
                 reranker: Optional[JinaReranker] = None):
        self.filepath = filepath
        self.es = es
        self.embedder = embedder
        self.reranker = reranker
        self.entries: list[dict] = []
        self.bm25 = BM25(k1=BM25_K1, b=BM25_B)
        self._qmat: Optional[np.ndarray] = None    # 问题向量矩阵 (N, dim)，归一化
        self._qmat_fp: str = ""                     # 对应条目指纹，变化则重建
        self.load()

    def load(self):
        if not self.filepath.exists():
            print(f"[知识库] 未找到 {self.filepath}，创建默认")
            self._create_default()
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.entries = data if isinstance(data, list) else \
                data.get("qa_pairs", data.get("entries", []))
            self._rebuild_bm25()
            print(f"[知识库] 已加载 {len(self.entries)} 条")
        except Exception as e:
            print(f"[知识库] 加载失败: {e}")
            self.entries = []

    def _rebuild_bm25(self):
        questions = [e["question"] for e in self.entries]
        self.bm25.fit(questions)
        self._qmat = None  # 条目变化后使内存向量失效，下次检索时重建

    # ---------------- 向量支撑（ES 不可用时的内存兜底） ----------------
    VECTORS_CACHE = BASE_DIR / "vectors_cache.json"

    @staticmethod
    def _fp(entries: list[dict]) -> str:
        raw = "|".join(f"{e['question']}::{e['answer']}" for e in entries)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _load_vector_cache(self) -> dict:
        try:
            if self.VECTORS_CACHE.exists():
                with open(self.VECTORS_CACHE, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save_vector_cache(self, cache: dict):
        try:
            with open(self.VECTORS_CACHE, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
        except Exception as e:
            print(f"[向量] 缓存写入失败: {e}")

    async def ensure_vectors(self) -> bool:
        """构建/加载内存问题向量矩阵，供 ES 不可用时的语义召回使用"""
        if not self.entries or not self.embedder.is_ready:
            return False
        fp = self._fp(self.entries)
        if self._qmat is not None and self._qmat_fp == fp:
            return True

        cache = self._load_vector_cache()
        questions = [e["question"] for e in self.entries]
        missing = [q for q in questions if cache.get(q) is None]
        if missing:
            try:
                vecs = await self.embedder.embed(missing)
                for q, v in zip(missing, vecs):
                    cache[q] = v
                self._save_vector_cache(cache)
                print(f"[向量] 已编码 {len(missing)} 条问题")
            except Exception as e:
                print(f"[向量] 编码失败: {e}")
                return False

        mat = np.asarray([cache[q] for q in questions], dtype=np.float32)
        norm = np.linalg.norm(mat, axis=1, keepdims=True)
        self._qmat = mat / np.maximum(norm, 1e-9)
        self._qmat_fp = fp
        print(f"[向量] 内存索引就绪: {self._qmat.shape}")
        return True

    async def _query_vector(self, query: str) -> Optional[list[float]]:
        if not self.embedder.is_ready:
            return None
        try:
            return (await self.embedder.embed([query]))[0]
        except Exception as e:
            print(f"[向量] 查询编码失败: {e}")
            return None

    def _memory_knn(self, query_vec: list[float], top_k: int) -> list[tuple[str, float]]:
        """内存余弦 kNN：与 ES cosine dense_vector 的 _score=(1+cos)/2 同口径"""
        if self._qmat is None:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        cos = self._qmat @ q
        order = np.argsort(-cos)[:top_k]
        return [(self.entries[int(i)]["question"], (1.0 + float(cos[i])) / 2.0) for i in order]

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"qa_pairs": self.entries, "meta": {"count": len(self.entries)}},
                      f, ensure_ascii=False, indent=2)

    def reload(self):
        self.load()

    async def index_to_es(self):
        """把整个知识库推到 ES（向量化 + 索引）"""
        if not self.es.is_ready or not self.embedder.is_ready:
            print("[知识库] ES 或 Jina 未就绪，跳过向量索引")
            return 0

        success, total = await self.es.bulk_index(self.entries, self.embedder)
        if success > 0:
            print(f"[知识库] ES 索引完成: {total} 条")
        else:
            print("[知识库] ES 索引失败，将使用本地 BM25 降级")
        return total

    async def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """
        统一检索入口：召回 → 融合 → 精排 → 阈值过滤

        与旧版的关键区别（修复点）：
        1. 本地 BM25 不再短路向量检索。旧版只要 BM25 有任意 score>0 就直接返回，
           而中文按单字切分导致几乎任何查询都会"命中"，Jina 语义检索实际很少被执行。
           现在 BM25 只作为**候选来源之一**参与融合，ES 不可用时才作为唯一来源。
        2. 所有候选统一归一到 0~1 语义分口径（余弦归一 (cos+1)/2），
           有 rerank 时再用 cross-encoder 精排覆盖为精排分。
        3. 输出带阈值语义字段，调用方据此决定"直接返回KB"还是"仅作LLM参考"。

        Returns:
            [{question, answer, score, score_kind, bm25, sim, source}, ...]
            score_kind: "rerank" | "semantic" | "bm25_only"
            按 score 降序；无候选时返回 []
        """
        if top_k is None:
            top_k = ES_SEARCH_K

        query = query.strip()
        if not query:
            return []

        # ---- 1. 召回：向量 + BM25 并行 ----
        if not self.es.is_ready:
            await self.ensure_vectors()

        sim_map: dict[str, float] = {}   # question -> 归一余弦分 0~1
        bm25_map: dict[str, float] = {}  # question -> BM25 原始分
        by_q = {e["question"]: e for e in self.entries}

        vec = await self._query_vector(query)
        if vec is not None:
            if self.es.is_ready:
                try:
                    for hit in await self.es.knn_search(vec, top_k * 2):
                        sim_map[hit["question"]] = hit["sim"]
                except Exception as e:
                    print(f"[检索] ES kNN 失败: {e}，改用内存向量")
            if not sim_map:
                for q, s in self._memory_knn(vec, top_k * 2):
                    sim_map[q] = s

        for idx, score in self.bm25.search(query, top_k * 2):
            q = self.entries[idx]["question"]
            bm25_map[q] = float(score)

        candidates = sorted(set(sim_map) | set(bm25_map),
                            key=lambda q: -(sim_map.get(q, 0.0)))
        if not candidates:
            print(f"[检索] '{query}' 无候选")
            return []

        # ---- 2. 融合排序（有精排时只取召回并集交给精排）----
        if not (self.reranker and self.reranker.is_ready):
            # 无精排：以归一语义分为主，BM25 命中作为同级 tie-break 加权
            merged = []
            for q in candidates:
                sim = sim_map.get(q, 0.0)
                bm = bm25_map.get(q, 0.0)
                has_bm = bm > 0
                # 仅 BM25 命中（ES/向量不可用）时的保守口径
                if sim == 0.0 and has_bm:
                    score, kind = min(0.5 + bm / 20.0, 0.95), "bm25_only"
                else:
                    score, kind = min(sim + (0.05 if has_bm else 0.0), 1.0), "semantic"
                merged.append({
                    "question": q, "answer": by_q[q]["answer"],
                    "score": round(score, 4), "score_kind": kind,
                    "bm25": round(bm, 4), "sim": round(sim, 4),
                })
            merged.sort(key=lambda x: -x["score"])
            out = [m for m in merged if self._keep(m)]
            if out:
                print(f"[检索] '{query}' → {len(out)} 条 (无精排, top: {out[0]['question']} {out[0]['score']:.3f})")
            else:
                print(f"[检索] '{query}' 阈值过滤后为空")
            return out[:top_k]

        # ---- 3. cross-encoder 精排 ----
        docs = [f"问：{q}\n答：{by_q[q]['answer']}" for q in candidates]
        ranked = await self.reranker.rerank(query, docs, max(RERANK_TOP_N, len(candidates)))
        if not ranked:
            # 精排失败 → 用已算好的召回结果降级，不重复编码
            self.reranker._ready = False
            print("[精排] 本次不可用，回退语义分口径")
            out = []
            for q in candidates:
                sim = sim_map.get(q, 0.0)
                bm = bm25_map.get(q, 0.0)
                if sim == 0.0 and bm > 0:
                    score, kind = min(0.5 + bm / 20.0, 0.95), "bm25_only"
                else:
                    score, kind = min(sim + (0.05 if bm > 0 else 0.0), 1.0), "semantic"
                item = {"question": q, "answer": by_q[q]["answer"], "score": round(score, 4),
                        "score_kind": kind, "bm25": round(bm, 4), "sim": round(sim, 4)}
                if self._keep(item):
                    out.append(item)
            out.sort(key=lambda x: -x["score"])
            return out[:top_k]

        out = []
        for pos, rel in ranked:
            if pos >= len(candidates):
                continue
            q = candidates[pos]
            item = {
                "question": q, "answer": by_q[q]["answer"],
                "score": round(float(rel), 4), "score_kind": "rerank",
                "bm25": round(bm25_map.get(q, 0.0), 4),
                "sim": round(sim_map.get(q, 0.0), 4),
            }
            if self._keep(item):
                out.append(item)

        if out:
            print(f"[精排] '{query}' → top: {out[0]['question']} (rerank {out[0]['score']:.3f})")
        else:
            print(f"[检索] '{query}' 精排后低于阈值，视为无匹配")
        return out[:top_k]

    def _keep(self, item: dict) -> bool:
        """按分数口径选择对应阈值过滤"""
        kind = item["score_kind"]
        if kind == "rerank":
            return item["score"] >= RETRIEVE_MIN_SCORE
        if kind == "bm25_only":
            return item["bm25"] >= BM25_CONTEXT_MIN
        return item["score"] >= SEMANTIC_MIN_KEEP

    def can_direct_answer(self, item: dict) -> bool:
        """是否够格直接返回KB答案（不走LLM改写）"""
        kind = item["score_kind"]
        if kind == "rerank":
            return item["score"] >= KB_DIRECT_MIN_SCORE
        if kind == "bm25_only":
            return item["bm25"] >= BM25_DIRECT_MIN_SCORE
        return item["score"] >= SEMANTIC_DIRECT_MIN

    def get_statistics(self) -> dict:
        return {"total": len(self.entries),
                "vectors_ready": self._qmat is not None,
                "rerank": bool(self.reranker and self.reranker.is_ready)}

    def _create_default(self):
        """默认知识库（与之前一致，保持兼容）"""
        self.entries = [
            {"question": "你好", "answer": "你好！欢迎来看看，有什么可以帮你的吗？"},
            {"question": "在吗", "answer": "在的，一直在，有什么事情随时说～"},
            {"question": "hello", "answer": "Hello! 欢迎来到我的主页，有什么想了解的？"},
            {"question": "哈喽", "answer": "哈喽你好呀～很高兴见到你！"},
            {"question": "早上好", "answer": "早上好！新的一天，元气满满～"},
            {"question": "晚上好", "answer": "晚上好呀！辛苦一天了，放松看看～"},
            {"question": "多少钱", "answer": "价格方面非常划算，私信我给您发详细报价单！"},
            {"question": "价格多少", "answer": "不同款式价格不同，私信我给您具体介绍。"},
            {"question": "怎么卖", "answer": "价格不贵，性价比很高，私信了解详情哦～"},
            {"question": "贵不贵", "answer": "一点都不贵！品质对得起价格，而且经常有优惠。"},
            {"question": "能不能便宜", "answer": "现在正好有活动价，比平时优惠不少～"},
            {"question": "有优惠吗", "answer": "有的！最近在做活动，私信我给您发专属优惠方案。"},
            {"question": "打折吗", "answer": "在搞活动，折扣力度挺大的，私信发您详情。"},
            {"question": "包邮吗", "answer": "全国包邮！部分地区次日达，放心下单～"},
            {"question": "怎么买", "answer": "点击主页下方小黄车就能直接下单，或者私信我帮您操作。"},
            {"question": "怎么下单", "answer": "下单很简单的，点购物车按提示走就行，不会我教您。"},
            {"question": "链接发我", "answer": "好的，马上把链接发您！"},
            {"question": "发链接", "answer": "链接来了，您直接点开就能看到详情页。"},
            {"question": "购买链接", "answer": "购买链接在这里，点进去选好款式下单就行。"},
            {"question": "有货吗", "answer": "有的，库存充足，热门款式码数都齐全。"},
            {"question": "还有吗", "answer": "还有的，刚补了一批货，赶紧下手哦～"},
            {"question": "什么时候发货", "answer": "下单后48小时内发出，发出后第一时间通知您。"},
            {"question": "几天到", "answer": "一般2-3天到货，偏远地区4-5天左右。"},
            {"question": "发货了吗", "answer": "我帮您查一下物流进度，稍等一下。"},
            {"question": "快递", "answer": "默认发顺丰/中通，安全又快速。"},
            {"question": "质量怎么样", "answer": "质量绝对放心，每件严格质检，好评率99%！"},
            {"question": "能退吗", "answer": "支持7天无理由退换货，有任何问题随时联系我们。"},
            {"question": "退货", "answer": "支持退换，质量问题我们承担运费。"},
            {"question": "售后", "answer": "完善的售后团队，购买后有任何问题都可以找我。"},
            {"question": "合作", "answer": "感谢关注！合作事宜欢迎私信详谈。"},
            {"question": "怎么合作", "answer": "合作方式灵活，私信沟通，期待您的联系。"},
            {"question": "联系方式", "answer": "主页简介里有联系方式，也可以直接私信我。"},
            {"question": "地址", "answer": "地址在主页简介里有标注，欢迎来看看。"},
            {"question": "教程", "answer": "教程发您了，跟着步骤操作就行。"},
            {"question": "谢谢", "answer": "不客气！有需要随时找我，祝您生活愉快！"},
            {"question": "嗯嗯", "answer": "好的呢，有什么需要随时说，我都在的～"},
            {"question": "有人吗", "answer": "在的在的，有什么可以帮您的？"},
        ]
        self._rebuild_bm25()
        self.save()
        print(f"[知识库] 已创建默认 ({len(self.entries)} 条)")


# ============================================================
# 回复引擎
# ============================================================
class ReplyEngine:
    """
    五引擎协同回复

    流程:
      0. 敏感词黑名单检查（命中→直接拦截）
      1. BM25 精准匹配（命中→直接返回答案）
      2. 新闻检测（命中→Tavily搜索 + LLM生成）
      3. Jina 向量 + LLM 生成自然回复
      4. 存储对话历史
    """

    def __init__(self, kb: KnowledgeBase, llm: LLMClient, llm_router: LLMClient, 
                 history: ConversationStore, sensitive_filter: SensitiveWordFilter, tavily: TavilyClient):
        self.kb = kb
        self.llm = llm
        self.llm_router = llm_router
        self.history = history
        self.sensitive_filter = sensitive_filter
        self.tavily = tavily

    # 问候语列表（匹配到直接清历史+返回知识库答案，不走 LLM）
    GREETING_WORDS = [
        "你好", "在吗", "在不在", "hello", "hi", "哈喽", "嗨",
        "早上好", "中午好", "晚上好", "下午好", "有人吗", "有人没",
        "在", "喂", "hey",
    ]

    # 消息路由类型
    ROUTE_TYPES = ["bm25", "news", "weather", "llm", "fallback"]

    # BM25 相关关键词（产品咨询、售后、物流、价格等）
    BM25_KEYWORDS = [
        "多少钱", "价格", "多少钱", "贵不贵", "便宜", "报价", "费用",
        "售后", "退货", "退款", "换货", "保修", "维修",
        "物流", "快递", "发货", "到货", "单号", "快递",
        "订单", "下单", "购买", "买", "卖", "商品", "产品",
        "教程", "怎么用", "使用", "操作", "步骤",
        "规格", "尺寸", "颜色", "款式", "型号",
        "库存", "有货", "没货", "缺货",
        "客服", "联系", "找你",
    ]

    # 新闻相关关键词
    NEWS_KEYWORDS = [
        "新闻", "报道", "消息",
        "新闻联播", "新闻资讯", "今日头条", "热搜", "热点",
        "新闻报道", "新闻动态", "新闻热点", "新闻事件",
        "news", "breaking news",
    ]

    NEWS_PHRASES = [
        "发生了什么", "什么情况", "怎么回事",
        "有什么新闻", "今天有什么新闻", "最近有什么新闻",
        "今日新闻", "最新消息", "今日热点",
    ]

    # 天气相关关键词
    WEATHER_KEYWORDS = [
        "天气", "天气预报", "温度", "气温",
        "下雨", "晴天", "阴天", "多云",
        "刮风", "风力", "湿度", "空气质量",
        "穿什么", "冷不冷", "热不热", "要不要带伞",
        "weather", "temperature", "forecast",
    ]

    @staticmethod
    def _is_greeting(message: str) -> bool:
        """判断是否纯问候语（只匹配完全等于问候词的情况）"""
        msg = message.strip().lower()
        if not msg:
            return False
        return msg in ReplyEngine.GREETING_WORDS

    async def _route_message(self, message: str) -> str:
        """
        智能分诊台 - 先关键词快速判断，再大模型精准确认
        
        Returns:
            "bm25" - 知识库精准匹配（产品咨询、售后、物流等）
            "news" - 新闻搜索（时事、热点、实时信息等）
            "llm"  - 大模型生成（闲聊、创意、知识问答等）
            "fallback" - 兜底
        """
        msg = message.strip().lower()
        if not msg:
            return "fallback"

        # 第一步：关键词快速判断（优先级高）
        for kw in ReplyEngine.NEWS_PHRASES:
            if kw.lower() in msg:
                print(f"[路由] '{message}' → news (关键词匹配)")
                return "news"
        
        for kw in ReplyEngine.NEWS_KEYWORDS:
            if kw.lower() in msg:
                print(f"[路由] '{message}' → news (关键词匹配)")
                return "news"
        
        for kw in ReplyEngine.BM25_KEYWORDS:
            if kw.lower() in msg:
                print(f"[路由] '{message}' → bm25 (关键词匹配)")
                return "bm25"
        
        for kw in ReplyEngine.WEATHER_KEYWORDS:
            if kw.lower() in msg:
                print(f"[路由] '{message}' → weather (关键词匹配)")
                return "weather"

        # 第二步：大模型精准确认（不确定时）
        if not self.llm_router.is_ready:
            return "llm"

        router_prompt = """分类: "{message}"

选择一个: bm25, news, llm

bm25=业务问题(产品/价格/售后/物流), news=新闻热点, llm=其他

只输出一个词。"""

        try:
            result = await self.llm_router.chat(
                [{"role": "user", "content": router_prompt.format(message=message)}],
                temperature=0.0,
                max_tokens=10
            )
            result = result.strip().lower()
            
            for route in ReplyEngine.ROUTE_TYPES:
                if result == route or result.startswith(route):
                    print(f"[路由] '{message}' → {route} (大模型确认)")
                    return route
            
            print(f"[路由] '{message}' → '{result}' (大模型不确定，回退到 llm)")
            return "llm"
        except Exception as e:
            print(f"[路由] 大模型路由失败: {e}，回退到 llm")
            return "llm"

    async def _rewrite_query(self, message: str, user_id: str) -> str:
        """
        多轮查询改写（condense question）
        把依赖上下文的短句（"能便宜点吗" / "那几天到"）改写成独立完整查询，
        再拿去检索。无历史或开关关闭时直接返回原消息。
        """
        if not QUERY_REWRITE_ENABLED or not self.llm_router.is_ready:
            return message
        history = self.history.get(user_id)
        if len(history) < 2:
            return message

        lines = []
        for i in range(0, min(len(history), 6), 2):
            lines.append(f"用户: {history[i]['content']}")
            if i + 1 < len(history):
                lines.append(f"客服: {history[i + 1]['content']}")
        context = "\n".join(lines)

        prompt = (
            "把最后一条用户消息改写成一句**脱离上下文也能看懂**的完整检索查询。\n"
            "保留原意，补全省略的产品/对象，不新增信息，不超过25字，只输出改写结果。\n\n"
            f"对话历史:\n{context}\n\n最后一条用户消息: {message}\n改写:"
        )
        try:
            out = await self.llm_router.chat(
                [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=40)
            out = (out or "").strip().strip('"“”').splitlines()[0].strip()
            if out and len(out) <= 60:
                if out != message:
                    print(f"[改写] '{message}' → '{out}'")
                return out
        except Exception as e:
            print(f"[改写] 失败: {e}，使用原消息")
        return message

    async def reply(self, message: str, user_id: str = "default",
                    msg_type: str = "text") -> tuple[str, str, float]:
        # ---- -1. 非文本消息（图片/语音/视频/表情/卡片）→ 话术 + 转人工 ----
        if msg_type != "text" or NONTEXT_KEYWORD_RE.match(message.strip()):
            mtype = msg_type if msg_type != "text" else \
                next((k for k in NONTEXT_PLACEHOLDERS
                      if f"[{k}]" == message.strip() or k in message.strip()), "other")
            # 抖音占位符文本 → 类型归一
            for kw, key in (("图片", "image"), ("视频", "video"), ("语音", "voice"),
                            ("表情", "emoji"), ("卡片", "card"), ("商品", "product"),
                            ("位置", "location")):
                if kw in message:
                    mtype = key
                    break
            handoff.mark(user_id, f"非文本消息({mtype})", message)
            miss_logger.log(user_id, message, "human_handoff", 0.0, mtype)
            type_word = NONTEXT_PLACEHOLDERS.get(mtype, "[非文本消息]")
            if mtype == "image":
                reply = "您发的图片我收到啦～为了给您准确的答复，麻烦用文字补充一下想咨询的问题，或直接留言，主播看到会马上回复您！"
            elif mtype == "voice":
                reply = "您的语音我这边暂时听不了～方便的话用文字说一下问题，我马上为您解答！"
            else:
                reply = f"您的{type_word.strip('[]')}消息我收到啦～为了给您准确答复，麻烦用文字补充一下问题，主播会尽快跟进！"
            self.history.add(user_id, "user", message or type_word)
            self.history.add(user_id, "assistant", reply)
            return reply, f"handoff_{mtype}", 0.0

        # ---- -0.5. 该会话处于待人工状态：不再自动抢答 ----
        if handoff.is_waiting(user_id):
            print(f"[转人工] {user_id} 待人处理中，跳过自动回复: {message[:40]!r}")
            miss_logger.log(user_id, message, "human_waiting", 0.0)
            return None, "human_waiting", 0.0

        if not message.strip():
            return "请问您想说什么？", "fallback", 0.0

        # ---- 0. 敏感词黑名单检查 ----
        blocked, matched_word = self.sensitive_filter.check(message)
        if blocked:
            print(f"[拦截] 用户 {user_id} 消息含敏感词 '{matched_word}': '{message[:50]}'")
            return "抱歉，您的消息包含违规内容，无法回复。", "blocked", 0.0

        # ---- 0.5. 问候语检测（独立于知识库，先于搜索执行）----
        if self._is_greeting(message):
            print(f"[问候] '{message}' → 清空历史，直接回复问候")
            self.history.clear(user_id)
            kb_results = await self.kb.retrieve(message)
            reply = kb_results[0]["answer"] if kb_results else "你好！欢迎来看看，有什么可以帮你的吗？"
            engine = kb_results[0]["score_kind"] if kb_results else "greeting"
            self.history.add(user_id, "user", message)
            self.history.add(user_id, "assistant", reply)
            return reply, engine, float(kb_results[0]["score"]) if kb_results else 0.0

        # ---- 1. 多轮查询改写 ----
        search_query = await self._rewrite_query(message, user_id)

        # ---- 2. 大模型分诊台（Router）----
        route = await self._route_message(message)

        # ---- 3. 检索（改写后的查询；无结果时回退原消息再检索一次）----
        kb_results = await self.kb.retrieve(search_query)
        if search_query != message and not kb_results:
            kb_results = await self.kb.retrieve(message)

        top = kb_results[0] if kb_results else None
        direct_ok = top is not None and self.kb.can_direct_answer(top)

        # 业务类问题：仅在**精排分数达标**时直接返回KB答案
        if route == "bm25" and direct_ok:
            print(f"[KB直答] '{message}' → '{top['question']}' "
                  f"({top['score_kind']} {top['score']:.3f})")
            reply = top["answer"]
            self.history.add(user_id, "user", message)
            self.history.add(user_id, "assistant", reply)
            return reply, f"kb_direct_{top['score_kind']}", float(top["score"])

        # 路由到新闻搜索
        if route == "news" and self.tavily.is_ready and self.llm.is_ready:
            try:
                print(f"[Tavily] '{message}' 路由到新闻搜索")
                news_results = await self.tavily.search(message, max_results=5)
                if news_results:
                    reply = await self._llm_reply_with_news(message, user_id, news_results)
                    self.history.add(user_id, "user", message)
                    self.history.add(user_id, "assistant", reply)
                    return reply, "tavily_news", 1.0
            except Exception as e:
                print(f"[Tavily] 搜索失败: {e}，回退到大模型")

        # 路由到天气查询
        if route == "weather" and self.tavily.is_ready:
            try:
                print(f"[Tavily] '{message}' 路由到天气查询")
                
                cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "重庆", "西安", "武汉", "南京", 
                          "天津", "苏州", "郑州", "长沙", "东莞", "宁波", "青岛", "沈阳", "合肥", "佛山"]
                detected_city = None
                for city in cities:
                    if city in message:
                        detected_city = city
                        break
                
                search_q = f"{detected_city or '全国'} {message} 实时天气"
                weather_results = await self.tavily.search(search_q, max_results=3)
                
                if weather_results:
                    if self.llm.is_ready:
                        reply = await self._llm_reply_with_weather(message, user_id, weather_results)
                    else:
                        reply = None
                    
                    if not reply or reply.strip() == "" or "天气预报" in reply or "首页" in reply:
                        reply = self._generate_weather_reply(message, weather_results)
                    
                    self.history.add(user_id, "user", message)
                    self.history.add(user_id, "assistant", reply)
                    return reply, "tavily_weather", 1.0
            except Exception as e:
                print(f"[Tavily] 天气搜索失败: {e}，回退到大模型")

        # 路由到大模型（或其他路由失败时回退）
        if self.llm.is_ready:
            try:
                print(f"[LLM] '{message}' {'路由到' if route == 'llm' else '回退到'}大模型 "
                      f"(KB参考: {len(kb_results)} 条)")
                reply = await self._llm_reply(message, user_id, kb_results)
                self.history.add(user_id, "user", message)
                self.history.add(user_id, "assistant", reply)
                return reply, "llm", 1.0
            except Exception as e:
                print(f"[LLM] 生成失败: {e}，降级")

        # ---- 4. 降级：KB 达标才直接返回，否则兜底 ----
        if direct_ok:
            reply = top["answer"]
            self.history.add(user_id, "user", message)
            self.history.add(user_id, "assistant", reply)
            return reply, f"kb_fallback_{top['score_kind']}", float(top["score"])

        # ---- 5. 兜底 ----
        fallback = "收到您的消息了，我稍后回复您～"
        self.history.add(user_id, "user", message)
        self.history.add(user_id, "assistant", fallback)
        return fallback, "fallback", 0.0

    async def _llm_reply(self, message: str, user_id: str,
                         kb_results: list[dict]) -> str:
        history = self.history.get(user_id)

        kb_context = ""
        if kb_results:
            lines = []
            for i, item in enumerate(kb_results[:3], 1):
                lines.append(f"{i}. Q: {item['question']}  →  A: {item['answer']}  (相关度: {item['score']:.2f})")
            kb_context = "\n".join(lines)

        # ---- 构建历史上下文文本（仅作语义参考） ----
        history_text = "（暂无历史对话）"
        if history:
            pairs = []
            for i in range(0, len(history), 2):
                user_msg = history[i]["content"] if i < len(history) else ""
                asst_msg = history[i + 1]["content"] if i + 1 < len(history) else ""
                pairs.append(f"用户: {user_msg}")
                if asst_msg:
                    pairs.append(f"你: {asst_msg}")
            history_text = "\n".join(pairs)

        import datetime
        today = datetime.datetime.now()
        date_str = today.strftime("%Y年%m月%d日")
        weekday_str = today.strftime("%A")
        weekday_map = {"Monday": "星期一", "Tuesday": "星期二", "Wednesday": "星期三", 
                       "Thursday": "星期四", "Friday": "星期五", "Saturday": "星期六", "Sunday": "星期日"}
        weekday_cn = weekday_map.get(weekday_str, weekday_str)

        system_prompt = """你是一个专业的抖音私信自动回复助手。

## 核心规则（必须遵守）
1. **只回答用户的最新一条消息**，不要回答历史中的任何旧问题
2. **历史对话仅用于理解上下文语义**（了解客户意图、场景），不是要你回答的问题
3. **基于知识库**：优先参考下方问答对，但自然融入，不要照搬
4. **语气自然**：中文口语化，适当带表情，像真人聊天
5. **隐藏身份**：绝不说"我是AI"、"自动回复"等
6. **不知道就礼貌表示稍后回复**
7. **简短**：一般不超过60字

## 当前时间信息
- 当前日期：{date_str}
- 当前星期：{weekday_cn}

## 知识库相关问答
{kb_context}

## 历史对话参考（仅用于理解上下文语义，共{max_history}轮）
{history_text}

## 用户最新消息
{current_message}

## 任务
- 只回复上方「用户最新消息」中的内容
- 历史对话中的旧问题已经回答过了，不要重复回答
- 只输出回复内容本身，不要加任何前缀或说明"""

        system_prompt = system_prompt.format(
            date_str=date_str,
            weekday_cn=weekday_cn,
            kb_context=kb_context or '（无直接匹配，礼貌表示「收到，稍后回复」）',
            history_text=history_text,
            max_history=MAX_HISTORY,
            current_message=message,
        )

        # 注意：只传当前消息，不传历史消息对象
        # 历史已作为文本嵌入 system prompt，仅作语义参考
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ]

        return await self.llm.chat(messages, temperature=0.7, max_tokens=300)

    @staticmethod
    def _generate_weather_reply(message: str, weather_results: list[dict]) -> str:
        """备用天气回复生成器（不使用LLM）"""
        if not weather_results:
            return "我帮您查了一下，暂时没找到实时天气信息哦～"
        
        import re
        
        for result in weather_results:
            content = result.get("content", "")
            
            temp_pattern = r'(\d{1,2})\s*[°℃C]'
            temps = re.findall(temp_pattern, content)
            
            if temps and len(temps) >= 2:
                low_temp = temps[0]
                high_temp = temps[1]
                
                conditions = ["晴", "多云", "阴", "雨", "雪", "雷", "雾", "霾"]
                condition = ""
                for c in conditions:
                    if c in content:
                        condition = c
                        break
                
                if condition:
                    return f"今天{condition}，气温 {low_temp}~{high_temp}°C 哦～😊"
                return f"今天气温 {low_temp}~{high_temp}°C 哦～😊"
            
            elif temps:
                temp = temps[0]
                return f"今天气温大概 {temp}°C 哦～😊"
            
            elif "雨" in content or "rain" in content.lower():
                return "今天有雨哦，出门记得带伞～☔"
            elif "晴" in content or "sunny" in content.lower():
                return "今天天气晴朗，适合出门～☀️"
            elif "阴" in content or "cloudy" in content.lower():
                return "今天阴天，记得添件衣服～☁️"
            elif "雪" in content or "snow" in content.lower():
                return "今天下雪哦，注意保暖～❄️"
        
        return "我帮您查了一下，暂时没找到实时天气信息哦～"

    async def _llm_reply_with_weather(self, message: str, user_id: str, weather_results: list[dict]) -> str:
        """结合 Tavily 搜索结果生成天气回复"""
        
        weather_context = ""
        if weather_results:
            lines = []
            for i, result in enumerate(weather_results[:3], 1):
                title = result.get("title", "")
                content = result.get("content", "")[:150]
                url = result.get("url", "")
                lines.append(f"{i}. {title}\n   {content}\n   来源: {url}")
            weather_context = "\n\n".join(lines)

        system_prompt = """你是一个专业的天气助手。

## 核心规则（必须遵守）
1. **基于下方天气搜索结果**回答用户的问题
2. **语气自然**：中文口语化，适当带表情，像真人聊天
3. **隐藏身份**：绝不说"我是AI"、"自动回复"等
4. **简短**：一般不超过60字
5. **引用来源**：可以引用搜索结果中的信息

## 天气搜索结果
{weather_context}

## 用户最新消息
{current_message}

## 任务
- 基于天气搜索结果回答用户问题
- 只输出回复内容本身，不要加任何前缀或说明"""

        system_prompt = system_prompt.format(
            weather_context=weather_context or '（暂无天气结果）',
            current_message=message,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ]

        return await self.llm.chat(messages, temperature=0.7, max_tokens=300)

    async def _llm_reply_with_news(self, message: str, user_id: str, news_results: list[dict]) -> str:
        """结合 Tavily 搜索结果生成新闻回复"""
        
        news_context = ""
        if news_results:
            lines = []
            for i, result in enumerate(news_results[:3], 1):
                title = result.get("title", "")
                content = result.get("content", "")[:100]
                url = result.get("url", "")
                lines.append(f"{i}. {title}\n   {content}\n   来源: {url}")
            news_context = "\n\n".join(lines)

        system_prompt = """你是一个专业的新闻资讯助手。

## 核心规则（必须遵守）
1. **基于下方新闻搜索结果**回答用户的问题
2. **语气自然**：中文口语化，适当带表情，像真人聊天
3. **隐藏身份**：绝不说"我是AI"、"自动回复"等
4. **简短**：一般不超过80字
5. **引用来源**：可以引用搜索结果中的信息

## 新闻搜索结果
{news_context}

## 用户最新消息
{current_message}

## 任务
- 基于新闻搜索结果回答用户问题
- 只输出回复内容本身，不要加任何前缀或说明"""

        system_prompt = system_prompt.format(
            news_context=news_context or '（暂无新闻结果）',
            current_message=message,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ]

        return await self.llm.chat(messages, temperature=0.7, max_tokens=300)


# ============================================================
# 全局初始化
# ============================================================
jina_embedder = JinaEmbedder(JINA_API_KEY)
jina_reranker = JinaReranker(JINA_API_KEY)
es_store = ESVectorStore()
knowledge_base = KnowledgeBase(KNOWLEDGE_FILE, es_store, jina_embedder, jina_reranker)
llm_client = LLMClient(LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)
llm_router_client = LLMClient(LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_ROUTER)
tavily_client = TavilyClient(TAVILY_API_KEY)
conversation_store = ConversationStore(max_rounds=MAX_HISTORY, max_age=MAX_HISTORY_AGE)
sensitive_filter = SensitiveWordFilter(SENSITIVE_WORDS_FILE)
reply_engine = ReplyEngine(knowledge_base, llm_client, llm_router_client, 
                           conversation_store, sensitive_filter, tavily_client)


# ============================================================
# API 模型
# ============================================================
class AskRequest(BaseModel):
    message: str
    user_id: str = "default"
    msg_type: str = "text"        # text / image / voice / video / emoji / card / ...
    tab_id: Optional[str] = None  # 插件标签页实例ID，用于单实例锁

class AskResponse(BaseModel):
    reply: Optional[str] = None
    matched: bool = False
    engine: str = "none"
    confidence: float = 0.0
    kb_engine: str = "none"
    handoff: bool = False         # 需要人工介入（插件据此弹通知并挂起该会话）

class KBEntry(BaseModel):
    question: str
    answer: str


class SensitiveWordRequest(BaseModel):
    word: str


# ============================================================
# API 端点
# ============================================================

@app.on_event("startup")
async def startup():
    """启动时连接 ES + 建索引 + 预热向量与精排"""
    await es_store.connect()
    if es_store.is_ready:
        await es_store.ensure_index()
        # 检查 ES 是否有数据，没有则索引
        count = await es_store.count()
        if count == 0 and knowledge_base.entries:
            print("[启动] ES 为空，正在索引知识库...")
            await knowledge_base.index_to_es()
        else:
            print(f"[启动] ES 已有 {count} 条文档")
    else:
        print("[启动] ES 不可用，使用内存向量 + 本地 BM25 降级")

    # 预热内存向量（ES 不可用时的语义召回兜底；缓存命中则零 API 开销）
    if knowledge_base.entries:
        await knowledge_base.ensure_vectors()


@app.on_event("shutdown")
async def shutdown():
    await es_store.close()


@app.get("/health")
async def health():
    es_count = await es_store.count()
    pending = handoff.list_pending()
    return {
        "status": "ok",
        "engine": {
            "llm_reply": {"ready": llm_client.is_ready, "model": LLM_MODEL},
            "llm_router": {"ready": llm_router_client.is_ready, "model": LLM_MODEL_ROUTER},
            "es": {"ready": es_store.is_ready, "docs": es_count},
            "jina": {"ready": jina_embedder.is_ready},
            "rerank": {"ready": jina_reranker.is_ready and RERANK_ENABLED,
                       "model": RERANK_MODEL},
            "bm25_local": True,
        },
        "kb_size": knowledge_base.get_statistics()["total"],
        "active_conversations": len(conversation_store.get_stats()),
        "pending_human": len(pending),          # 待人工会话数
        "selector_alert": zero_scan_streak >= ZERO_SCAN_ALERT_ROUNDS,  # 疑似选择器失效
    }


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    msg_type = (request.msg_type or "text").strip().lower()
    if msg_type not in NONTEXT_PLACEHOLDERS and msg_type != "text":
        msg_type = "other"
    if not request.message.strip() and msg_type == "text":
        raise HTTPException(status_code=400, detail="消息不能为空")
    if not request.message.strip():
        request.message = NONTEXT_PLACEHOLDERS.get(msg_type, "[非文本消息]")

    reply, engine, confidence = await reply_engine.reply(
        message=request.message, user_id=request.user_id, msg_type=msg_type,
    )

    # 兜底未命中 → 回流日志，供运营补知识库
    if engine in ("fallback", "none"):
        miss_logger.log(request.user_id, request.message, engine, confidence, msg_type)

    # 反映真实检索后端，而非仅 ES 连接状态
    if es_store.is_ready:
        kb_backend = "es_knn"
    elif knowledge_base._qmat is not None:
        kb_backend = "memory_knn"
    else:
        kb_backend = "bm25_only"

    return AskResponse(
        reply=reply,
        matched=engine not in ("fallback", "none", "human_waiting"),
        engine=engine,
        confidence=confidence,
        kb_engine=kb_backend + ("+rerank" if (jina_reranker.is_ready and RERANK_ENABLED) else ""),
        handoff=engine.startswith("handoff_") or engine == "human_waiting",
    )


@app.get("/pending")
async def list_pending():
    """待人工会话队列（popup 展示）"""
    items = handoff.list_pending()
    return {"count": len(items), "pending": items}


@app.post("/pending/resolve")
async def resolve_pending(user_id: str):
    return {"resolved": handoff.resolve(user_id)}


@app.post("/heartbeat")
async def heartbeat(tab_id: str, scanned: int = 0, enabled: bool = False,
                    url: str = "", error: str = ""):
    """插件每轮扫描上报，用于检测选择器失效/服务器离线时的静默失败"""
    global zero_scan_streak
    heartbeat_state[tab_id] = {
        "ts": time.time(), "scanned": scanned,
        "enabled": enabled, "url": url[:200], "error": error[:200],
    }
    # 简单告警：启用状态下连续上报 scanned=0，提示选择器可能已失效
    if enabled and scanned == 0 and not error:
        zero_scan_streak += 1
        if zero_scan_streak in (1, ZERO_SCAN_ALERT_ROUNDS) or zero_scan_streak % 20 == 0:
            print(f"[心跳] ⚠️ 连续 {zero_scan_streak} 轮扫描到 0 条消息，"
                  f"若持续出现可能是抖音改版导致选择器失效")
    else:
        zero_scan_streak = 0
    return {"ok": True}


@app.get("/miss/top")
async def top_misses(limit: int = 50):
    """未命中/转人工问题聚合，导出后可补充知识库"""
    return {"misses": miss_logger.top_misses(limit)}


@app.post("/reload")
async def reload_kb():
    """热重载知识库"""
    knowledge_base.reload()
    if es_store.is_ready:
        await knowledge_base.index_to_es()
    return {"status": "ok", "kb_size": knowledge_base.get_statistics()["total"],
            "es_ready": es_store.is_ready}


@app.post("/es/reindex")
async def es_reindex():
    """手动重建 ES 向量索引"""
    if not es_store.is_ready:
        raise HTTPException(status_code=503, detail="ES 未连接")
    await es_store.delete_index()
    await es_store.ensure_index()
    total = await knowledge_base.index_to_es()
    return {"status": "ok", "indexed": total, "total_kb": len(knowledge_base.entries)}


@app.get("/es/info")
async def es_info():
    """ES 信息"""
    if not es_store.is_ready:
        return {"status": "disconnected"}
    count = await es_store.count()
    import httpx
    try:
        async with httpx.AsyncClient(verify=False) as c:
            resp = await c.get(ES_HOST, auth=(ES_USER, ES_PASSWORD))
            version = resp.json().get("version", {}).get("number", "?")
    except Exception:
        version = "?"
    return {"status": "connected", "version": version, "docs": count,
            "embedding": {"model": JINA_MODEL, "dims": EMBED_DIM}}


@app.get("/kb/list")
async def list_kb():
    return {"total": len(knowledge_base.entries),
            "entries": [{"q": e["question"], "a": e["answer"][:60]}
                        for e in knowledge_base.entries]}


@app.post("/kb/add")
async def add_kb_entry(entry: KBEntry):
    if not entry.question.strip() or not entry.answer.strip():
        raise HTTPException(status_code=400)
    knowledge_base.entries.append({"question": entry.question.strip(), "answer": entry.answer.strip()})
    knowledge_base.save()
    knowledge_base._rebuild_bm25()
    # 也索引到 ES
    if es_store.is_ready and jina_embedder.is_ready:
        try:
            vec = (await jina_embedder.embed([entry.question]))[0]
            await es_store.index_entry({"question": entry.question, "answer": entry.answer}, vec)
        except Exception as e:
            print(f"[ES] 索引新条目失败: {e}")
    return {"status": "ok", "total": len(knowledge_base.entries)}


@app.post("/kb/batch")
async def add_kb_batch(entries: list[KBEntry]):
    added = 0
    for e in entries:
        if e.question.strip() and e.answer.strip():
            knowledge_base.entries.append({"question": e.question.strip(), "answer": e.answer.strip()})
            added += 1
    if added:
        knowledge_base.save()
        knowledge_base._rebuild_bm25()
        if es_store.is_ready:
            await knowledge_base.index_to_es()
    return {"status": "ok", "added": added, "total": len(knowledge_base.entries)}


@app.get("/history/{user_id}")
async def get_history(user_id: str):
    return {"user_id": user_id, "history": conversation_store.get(user_id)}


@app.post("/history/{user_id}/clear")
async def clear_history(user_id: str):
    conversation_store.clear(user_id)
    return {"status": "ok"}


@app.get("/sensitive/list")
async def sensitive_list():
    """查看所有敏感词"""
    return {"total": len(sensitive_filter.get_words()), "words": sensitive_filter.get_words()}


@app.post("/sensitive/add")
async def sensitive_add(req: SensitiveWordRequest):
    """添加敏感词"""
    added = sensitive_filter.add_word(req.word)
    return {"status": "ok", "added": added, "total": len(sensitive_filter.get_words())}


@app.post("/sensitive/remove")
async def sensitive_remove(req: SensitiveWordRequest):
    """删除敏感词"""
    removed = sensitive_filter.remove_word(req.word)
    return {"status": "ok", "removed": removed, "total": len(sensitive_filter.get_words())}


@app.get("/sensitive/stats")
async def sensitive_stats():
    """敏感词统计"""
    return sensitive_filter.get_stats()


@app.get("/stats")
async def stats():
    es_count = await es_store.count()
    return {
        "knowledge_base": knowledge_base.get_statistics(),
        "llm": {"model": LLM_MODEL, "ready": llm_client.is_ready},
        "es": {"ready": es_store.is_ready, "docs": es_count},
        "jina": {"ready": jina_embedder.is_ready},
        "conversations": conversation_store.get_stats(),
        "config": {
            "search": {"es_knn_boost": ES_KNN_BOOST, "es_bm25_boost": ES_BM25_BOOST},
            "history": {"max_rounds": MAX_HISTORY, "max_age_seconds": MAX_HISTORY_AGE},
        },
    }


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))

    es_status = "⚠️  未连接" if not es_store.is_ready else "✅ 已连接"
    es_docs = " (0 docs)" if not es_store.is_ready else ""

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║         抖音自动回复助手 - LLM + ES 向量数据库 + BM25        ║
╠══════════════════════════════════════════════════════════════╣
║  地址:   http://localhost:{port:<5}                              ║
║  LLM:    {'✅ ' + LLM_MODEL if llm_client.is_ready else '⚠️  未配置'}║
║  ES:     {es_status} (ES 9.x + dense_vector)║
║  编码:   {'✅ Jina Embeddings v3' if jina_embedder.is_ready else '⚠️  未配置'} (dim={EMBED_DIM})    ║
║  搜索:   kNN + BM25 混合 (RRF融合)                            ║
║  历史:   每用户 {MAX_HISTORY} 轮 | {MAX_HISTORY_AGE}s 超时              ║
║  知识库: {len(knowledge_base.entries):<4} 条 (本地JSON + ES向量索引)          ║
╚══════════════════════════════════════════════════════════════╝
    """)

    if not es_store.is_ready:
        print("⚠️  ES 未连接，将使用本地 BM25 降级。")
        print("   检查: curl -k https://elastic:密码@127.0.0.1:9200\n")

    uvicorn.run(app, host="0.0.0.0", port=port)
