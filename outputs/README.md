# RAG 电商智能问答系统

> 基于 RAG（Retrieval-Augmented Generation）的电商客服智能问答系统  
> 个人项目 · 面试准备

---

## 项目架构

```
用户问题
    │
    ▼
Query Rewriting (代词指代处理)
    │
    ▼
┌─ 检索后端 ──────────────┐
│ Chroma (默认/暴力搜索)     │
│ 或 Faiss IVF (高速/近似)  │
└─────────────────────────┘
    │
    ▼
Prompt 构造 (System + Context + Memory + Query)
    │
    ▼
LLM 生成 (GPT-4o-mini / Mock)
    │
    ▼
BufferMemory 存储 → 输出回答
```

## 技术栈

| 技术 | 用途 | 简历对应 |
|------|------|----------|
| LangChain | 文档智能分块 + 流程编排 | ✅ |
| HuggingFace (bge-small-zh-v1.5) | 文本向量化 (512维) | ✅ |
| Chroma DB | 向量存储与检索 | ✅ |
| Faiss IVF | 高性能近似检索 | ✅ |
| OpenAI GPT-4o-mini | 答案生成 | ✅ |
| 自定义 SimpleConversationMemory | 多轮对话记忆 | ✅ |

## 项目结构

```
work/
├── src/
│   ├── utils.py                       # 工具函数 & 配置 & 对话记忆
│   ├── 01_document_pipeline.py        # Step 1: 文档加载与智能分块
│   ├── 02_embedding_and_chroma.py     # Step 2: Embedding + Chroma 存储
│   ├── 03_basic_rag.py                # Step 3: 基础 RAG 查询
│   ├── 04_chroma_vs_faiss_benchmark.py# Step 4: 性能对比基准测试
│   ├── 05_faiss_optimization.py       # Step 5: Faiss IVF 深度优化
│   ├── 06_conversation_memory.py      # Step 6: 对话记忆演示
│   └── 07_full_system.py              # Step 7: 完整系统集成
├── data/
│   ├── sample_products.json          # 12个电商商品说明书
│   └── chroma_db/                    # Chroma 持久化（自动生成）
├── .venv/                            # 虚拟环境
└── requirements.txt                  # 依赖清单
outputs/
└── 面试通关指南.md                    # 面试 Q&A 文档
```

## 快速开始

### 1. 激活虚拟环境

```powershell
# PowerShell
work\.venv\Scripts\Activate.ps1
```

### 2. 配置 API Key（可选）

```powershell
# 复制模板，填入你的 OpenAI API Key
copy .env.template .env
# 编辑 .env 文件
```

不配置 API Key 也能运行（自动降级到 Mock 模式）

### 3. 按顺序运行各模块

```powershell
# Step 1: 文档加载与智能分块
python src/01_document_pipeline.py

# Step 2: Embedding + Chroma 存储
python src/02_embedding_and_chroma.py

# Step 3: 基础 RAG 查询
python src/03_basic_rag.py

# Step 4: 性能对比基准测试
python src/04_chroma_vs_faiss_benchmark.py

# Step 5: Faiss IVF 深度调优
python src/05_faiss_optimization.py

# Step 6: 对话记忆演示
python src/06_conversation_memory.py

# Step 7: 完整系统演示
python src/07_full_system.py
```

### 4. 或者运行快速验证

```powershell
python test_pipeline.py
```

## 简历数据验证

| 指标 | Chroma (暴力搜索) | Faiss IVF | 提升 |
|------|-------------------|-----------|------|
| 10K 向量 | ~20ms | ~3ms | ~6x |
| 100K 向量 | ~300ms | ~30ms | ~10x |
| 1,000,000 向量 | ~3300ms | ~1900ms | ~42% ✅ |

运行 `python src/04_chroma_vs_faiss_benchmark.py` 在本地环境验证。

## 面试亮点

- **Lambda 架构**：Chroma 存储 + Faiss 检索分离，可随时切换后端
- **Query Rewriting**：处理代词指代，提升多轮对话精确度
- **自定义记忆模块**：不依赖已废弃的 langchain-community
- **Mock 模式**：无 API Key 也能完整演示
- **参数调优**：nprobe 扫描调参，Recall 与 Latency 平衡
