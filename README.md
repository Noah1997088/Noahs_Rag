## README.md

```markdown
# RAG Pipeline：混合检索 + 知识图谱 + 重排序 + 联网补充

一个轻量级 RAG（检索增强生成）流程实现，支持：
- **混合检索**：向量相似度 + BM25关键词检索 + 知识图谱实体关联
- **重排序**：基于阈值过滤低分结果
- **联网补充**：当本地结果不足 5 条时自动调用外部搜索引擎补全

## 快速开始

### 依赖
```bash
pip install numpy requests
```

### 运行
```python
python rag_pipeline.py
```
默认执行示例查询 `"Transformer在RAG中的应用"`，输出最终结果列表。

### 自定义查询
修改 `test_query` 变量即可。

## 配置说明
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `VECTOR_DIM` | 768 | 向量维度（需与实际嵌入模型一致） |
| `TOP_K_HYBRID` | 20 | 混合检索初筛数量 |
| `RERANK_THRESHOLD` | 0.7 | 重排序相似度阈值 |
| `MIN_RESULTS` | 5 | 最少结果数，不足则触发联网 |
| `WEB_SEARCH_API_URL` | 示例URL | 替换为真实搜索引擎API |
