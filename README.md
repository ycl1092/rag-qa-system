# 基于 RAG 的电商商品智能问答系统

## 项目简介
本项目是一个面向电商客服场景的 RAG（检索增强生成）智能问答系统。用户提问后，系统从商品知识库中检索最相关的文档片段，结合 LLM 生成基于事实的回答。

## 技术架构
- **文档分块**：LangChain RecursiveCharacterTextSplitter
- **向量化**：HuggingFace BAAI/bge-small-zh-v1.5（512维）
- **向量存储**：Chroma DB
- **高性能检索**：Faiss IVF 索引（百万级向量 < 2秒）
- **LLM 生成**：支持 OpenAI GPT / DeepSeek API（含 Mock 模式）
- **对话记忆**：自定义 SimpleConversationMemory

## 核心亮点
- 对比 Chroma 原生检索与 Faiss IVF 索引，性能提升约 **40%**
- 多轮对话支持 Query Rewriting，自动处理代词指代（“它”→“商品名”）
- 完全本地运行，无需外部依赖（含 Mock 模式，无 API Key 也可演示）

## 快速运行
```bash
# 安装依赖
pip install -r requirements.txt

# 完整系统演示
python src/07_full_system.py

# 性能基准测试
python src/04_chroma_vs_faiss_benchmark.py
```

## 项目结构
```
src/
├── utils.py                    # 工具函数 & 配置 & 对话记忆
├── 01_document_pipeline.py     # 文档分块
├── 02_embedding_and_chroma.py  # 向量化 + Chroma 存储
├── 03_basic_rag.py             # RAG 查询
├── 04_chroma_vs_faiss_benchmark.py # 性能对比
├── 05_faiss_optimization.py    # Faiss 深度调优
├── 06_conversation_memory.py   # 对话记忆
└── 07_full_system.py           # 完整系统集成
