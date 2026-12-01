"""
RAG Pipeline: 混合检索 + 知识图谱检索 → 重排序(阈值) → 若结果不足5条则联网检索
"""

import numpy as np
from typing import List, Dict, Tuple
import json
import requests  # 用于联网搜索（示例用）

# ==================== 配置 ====================
VECTOR_DIM = 768           # 向量维度（示例）
TOP_K_HYBRID = 20          # 混合检索初筛数量
RERANK_THRESHOLD = 0.7     # 重排序相似度阈值
MIN_RESULTS = 5            # 最少结果数，不足则触发联网
WEB_SEARCH_API_URL = "https://api.example.com/search"  # 替换为真实API

# ==================== 模拟数据层 ====================
# 实际项目中应接入向量数据库、BM25索引、知识图谱等
class MockVectorStore:
    """模拟向量存储，返回随机向量和文档"""
    def __init__(self):
        self.documents = [
            {"id": 1, "text": "深度学习是一种机器学习方法"},
            {"id": 2, "text": "Transformer架构广泛应用于NLP"},
            {"id": 3, "text": "知识图谱由实体和关系组成"},
            {"id": 4, "text": "RAG结合检索与生成提升答案质量"},
            {"id": 5, "text": "注意力机制是Transformer的核心"},
            {"id": 6, "text": "向量数据库用于高效相似度搜索"},
            {"id": 7, "text": "BM25是一种经典的关键词检索算法"},
        ]
        self.vectors = np.random.rand(len(self.documents), VECTOR_DIM).astype(np.float32)

    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """余弦相似度搜索，返回 (doc_id, score) 列表"""
        scores = np.dot(self.vectors, query_vector.T).flatten()
        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(self.documents[i]["id"]), float(scores[i])) for i in top_indices]

class MockBM25Index:
    """模拟BM25关键词检索"""
    def __init__(self):
        self.documents = {
            1: "深度学习 机器学习",
            2: "Transformer NLP",
            3: "知识图谱 实体 关系",
            4: "RAG 检索 生成",
            5: "注意力机制 Transformer",
            6: "向量数据库 相似度",
            7: "BM25 关键词 检索"
        }

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        """简单分词匹配，返回 (doc_id, score)"""
        query_words = set(query.lower().split())
        scores = {}
        for doc_id, text in self.documents.items():
            words = set(text.lower().split())
            overlap = len(query_words & words)
            if overlap > 0:
                scores[doc_id] = overlap / max(len(query_words), len(words))
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(doc_id, score) for doc_id, score in sorted_items]

class MockKnowledgeGraph:
    """模拟知识图谱检索（基于实体链接）"""
    def __init__(self):
        self.entity_to_text = {
            "Transformer": "Transformer是一种基于自注意力的神经网络架构",
            "RAG": "Retrieval-Augmented Generation，检索增强生成",
            "知识图谱": "知识图谱以图结构表示实体及其关系",
        }

    def retrieve(self, query: str) -> List[str]:
        """从查询中提取实体并返回对应描述"""
        results = []
        for entity, desc in self.entity_to_text.items():
            if entity in query:
                results.append(f"[KG]{entity}: {desc}")
        return results

# ==================== 核心组件 ====================
class HybridRetriever:
    """混合检索：向量检索 + 关键词检索 + 知识图谱检索"""
    def __init__(self):
        self.vector_store = MockVectorStore()
        self.bm25 = MockBM25Index()
        self.knowledge_graph = MockKnowledgeGraph()

    def embed_query(self, query: str) -> np.ndarray:
        """将查询转为向量（此处用随机模拟）"""
        # 实际使用Sentence-BERT等模型
        return np.random.rand(VECTOR_DIM).astype(np.float32)

    def retrieve(self, query: str, top_k: int = TOP_K_HYBRID) -> List[Dict]:
        """
        返回混合检索结果，每个元素包含：
        - doc_id: 文档ID
        - text: 文档内容
        - vector_score: 向量相似度
        - bm25_score: BM25得分
        - kg_info: 知识图谱附加信息（字符串列表）
        - hybrid_score: 综合得分（可自定义融合策略）
        """
        # 1. 向量检索
        query_vec = self.embed_query(query)
        vec_results = self.vector_store.search(query_vec, top_k)

        # 2. BM25检索
        bm25_results = self.bm25.search(query, top_k)

        # 3. 知识图谱检索
        kg_texts = self.knowledge_graph.retrieve(query)

        # 合并结果
        doc_scores = {}  # doc_id -> {vector_score, bm25_score}
        for doc_id, score in vec_results:
            doc_scores.setdefault(doc_id, {}).update({"vector_score": score})
        for doc_id, score in bm25_results:
            doc_scores.setdefault(doc_id, {}).update({"bm25_score": score})

        # 构建最终候选列表
        candidates = []
        for doc_id, scores in doc_scores.items():
            doc = next(d for d in self.vector_store.documents if d["id"] == doc_id)
            vector_score = scores.get("vector_score", 0.0)
            bm25_score = scores.get("bm25_score", 0.0)
            # 融合得分（可调节权重）
            hybrid_score = 0.6 * vector_score + 0.4 * bm25_score
            candidates.append({
                "doc_id": doc_id,
                "text": doc["text"],
                "vector_score": vector_score,
                "bm25_score": bm25_score,
                "hybrid_score": hybrid_score,
                "kg_info": kg_texts  # 同一查询的KG结果附加到每个候选上
            })

        # 按混合得分降序排列
        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return candidates[:top_k]


class Reranker:
    """基于阈值的重排序器（可扩展为Cross-Encoder）"""
    def rerank(self, candidates: List[Dict], query: str, threshold: float = RERANK_THRESHOLD) -> List[Dict]:
        """
        对候选集重新评分，并过滤低于阈值的项。
        此处简单使用hybrid_score作为最终分，实际可用更复杂的模型。
        """
        filtered = [c for c in candidates if c["hybrid_score"] >= threshold]
        filtered.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return filtered


class WebSearcher:
    """联网检索（示例使用requests）"""
    def search(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        调用外部搜索引擎，返回结果列表。
        实际需替换为真实API（如Bing Search API、SerpAPI等）。
        """
        params = {"q": query, "count": num_results}
        try:
            resp = requests.get(WEB_SEARCH_API_URL, params=params, timeout=5)
            data = resp.json()
            # 假设返回格式：{"results": [{"title":..., "snippet":..., "url":...}]}
            results = []
            for item in data.get("results", []):
                results.append({
                    "source": "web",
                    "title": item.get("title"),
                    "text": item.get("snippet"),
                    "url": item.get("url")
                })
            return results
        except Exception as e:
            print(f"Web search failed: {e}")
            return []


class RAGPipeline:
    """完整RAG流程"""
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.web_searcher = WebSearcher()

    def run(self, query: str) -> Dict:
        """
        执行RAG流程：
        1. 混合检索 + KG检索
        2. 重排序（阈值过滤）
        3. 若结果<MIN_RESULTS，补充联网检索
        返回最终结果列表和元信息。
        """
        # Step 1: 混合检索
        candidates = self.retriever.retrieve(query)
        print(f"[Hybrid] Retrieved {len(candidates)} candidates.")

        # Step 2: 重排序
        final_results = self.reranker.rerank(candidates, query)
        print(f"[Rerank] After threshold filtering: {len(final_results)} results.")

        # Step 3: 判断是否需联网
        if len(final_results) < MIN_RESULTS:
            needed = MIN_RESULTS - len(final_results)
            print(f"[Web] Only {len(final_results)} local results, fetching {needed} from web...")
            web_results = self.web_searcher.search(query, num_results=needed)
            # 将联网结果加入最终列表（可附加来源标记）
            for wr in web_results:
                final_results.append(wr)
            print(f"[Web] Added {len(web_results)} web results.")

        # 整理输出
        output = {
            "query": query,
            "total_results": len(final_results),
            "results": final_results
        }
        return output


# ==================== 使用示例 ====================
if __name__ == "__main__":
    pipeline = RAGPipeline()
    test_query = "Transformer在RAG中的应用"
    result = pipeline.run(test_query)

    print("\n========== Final Results ==========")
    for idx, res in enumerate(result["results"]):
        print(f"{idx+1}. {res.get('text', '')[:80]}...")
        if "kg_info" in res and res["kg_info"]:
            print(f"   KG附加: {res['kg_info']}")
        if "source" in res:
            print(f"   来源: {res['source']}")
        print()
