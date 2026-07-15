"""
====================================================================
模块 3：RAG 检索增强生成（Retrieval-Augmented Generation）
====================================================================

【本模块的目标】
将 Chroma 检索到的相关文档片段 + 用户问题 = 构造 Prompt → 调用 LLM 生成回答。

【面试核心知识点 - RAG 整体架构】

    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │  User Query  │────▶│   Retriever  │────▶│  Context    │
    │  "滤芯多久换" │     │  (Chroma)   │     │  Top-K Docs │
    └─────────────┘     └─────────────┘     └─────────────┘
                                                  │
    ┌─────────────┐     ┌─────────────┐          │
    │  Answer      │◀────│   LLM       │◀─────────┘
    │  "建议6-12月" │     │  (GPT-4o)   │  + Query
    └─────────────┘     └─────────────┘

★ 面试必问：RAG 相比单纯用 LLM 的优势？
1. 知识更新：无需重新训练模型，更新数据库即可
2. 幻觉控制：LLM 基于检索到的真实文档回答，减少胡编乱造
3. 知识范围：可以覆盖 LLM 训练数据之外的信息（如你的私有商品数据）
4. 可追溯：回答可以追溯到具体文档段落，便于审计和debug
5. 成本低：相比微调（Fine-tuning），RAG 成本低得多

★ RAG 的三大痛点（面试加分点）：
1. 检索质量：如果检索到的文档不相关，LLM 再强也会答非所问
2. 上下文窗口：文档太多可能超出 LLM 限制（但现代大模型窗口很大）
3. 答案冲突：多个文档信息矛盾时，LLM 需要做信息融合
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Config, load_sample_products, LLMClient


def build_prompt(query: str, context_docs: list) -> list:
    """★ 构造 RAG 的 Prompt
    
    这是你简历中的关键环节：
    "结合Prompt模板输入GPT-API生成回答"
    
    Prompt 设计原则：
    1. 系统角色（System Role）：告诉 LLM 它的身份和任务
    2. 上下文信息（Context）：检索到的相关文档
    3. 用户问题（User）：实际的查询
    4. 约束条件：防止 LLM 脱离文档内容
	
    面试追问：
    Q: Prompt 为什么要区分 system / user 角色？
    A: System message 设置行为和约束（优先级更高），
       User message 是具体的请求。OpenAI API 对这两者权重不同。
    
    Q: 如何减少 LLM 幻觉？
    A: 我们的 Prompt 写明了"如果上下文中没有相关信息，请直接说明不知道"
       这个指令（也称"拒答指令"）是控制幻觉的最基础手段。
	   
    Q: 怎么判断 Prompt 设计得好不好？
    A: 可以做 A/B 测试或评估（如 RAGAS 框架、人工评估）。
    """
    # 组装上下文文本
    context_text = "\n\n---\n\n".join([
        f"[来源：{doc.metadata.get('product_name', '未知商品')}]\n{doc.page_content}"
        for doc in context_docs
    ])
    
    # ★ 系统角色 + 任务定义 + 约束条件
    system_prompt = """你是一位专业的电商客服助手，你的职责是根据产品说明书的信息，准确、友好地回答顾客的问题。

请遵循以下规则：
1. 仅根据提供的上下文信息回答问题，不要编造不存在的信息
2. 如果上下文中没有相关信息，请直接说明"根据提供的产品手册，我没有找到相关信息"
3. 回答要简洁自然，用中文
4. 如果问题涉及多个商品的需求，可以综合多个来源的信息
5. 适当引用信息出处（商品名称）
6. 回答问题后可以补充相关的产品建议"""
    
    # 用户问题部分
    user_prompt = f"""请根据以下产品说明书信息回答顾客的问题。

【上下文信息】
{context_text}

【顾客问题】
{query}

请给出准确、专业的回答："""
    
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def rag_query(query: str, vector_store, llm_client: LLMClient, k: int = 3) -> str:
    """★ 完整的 RAG 查询流程
    
    这是你的简历中描述的完整流程：
    "用户提问时自动检索最相关片段，结合Prompt模板输入GPT-API生成回答"
    
    三步走：
    1. Retrieve（检索）：从向量库中找到最相关的 k 个文档
    2. Augment（增强）：将检索结果 + 用户问题构造为 Prompt
    3. Generate（生成）：调用 LLM 生成最终回答
    """
    print(f"\n{'='*60}")
    print(f"🔍 RAG Query: {query}")
    print(f"{'='*60}")
    
    # Step 1: Retrieve - 从 Chroma 检索相关文档
    print("⏳ Step 1/3: 检索相关文档...")
    retrieved_docs = vector_store.similarity_search(query, k=k)
    print(f"   → 检索到 {len(retrieved_docs)} 个相关片段")
    for i, doc in enumerate(retrieved_docs):
        print(f"      [{i+1}] {doc.metadata['product_name']} - {doc.page_content[:60]}...")
    
    # Step 2: Augment - 构造 Prompt
    print("⏳ Step 2/3: 构造 Prompt...")
    messages = build_prompt(query, retrieved_docs)
    print(f"   → System Prompt 长度: {len(messages[0]['content'])} 字符")
    print(f"   → Context + Query 长度: {len(messages[1]['content'])} 字符")
    
    # Step 3: Generate - 调用 LLM
    print("⏳ Step 3/3: 调用 LLM 生成回答...")
    answer = llm_client.chat(messages)
    print(f"   → 回答生成完成")
    
    return answer


def interactive_demo(vector_store, llm_client: LLMClient):
    """交互式 RAG 演示"""
    print("\n" + "=" * 60)
    print("💬 RAG 智能问答 - 交互式演示")
    print("=" * 60)
    print("(输入 'q' 退出)\n")
    
    while True:
        query = input("\n❓ 请输入您的问题: ").strip()
        if query.lower() in ("q", "quit", "exit"):
            break
        
        answer = rag_query(query, vector_store, llm_client)
        print(f"\n🤖 AI 客服回答:\n{answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("🔬 RAG 检索增强生成 - 完整演示")
    print("=" * 60)
    
    # 1. 加载配置
    config = Config.load()
    
    # 2. 初始化 LLM 客户端
    llm_client = LLMClient(config)
    
    # 3. 从 Chroma 加载已构建好的向量存储
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    
    print("\n⏳ 加载已有 Chroma 数据库...")
    persist_dir = config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name="product_manuals",
    )
    print(f"✅ Chroma 加载完成，共 {vector_store._collection.count()} 个文档")
    
    # 4. 尝试几个预设查询
    test_queries = [
        "空气净化器的滤芯多久需要更换？",
        "电动牙刷有几种清洁模式？",
        "索尼耳机可以连几台设备？",
    ]
    
    for query in test_queries:
        answer = rag_query(query, vector_store, llm_client)
        print(f"\n🤖 AI 客服回答:\n{answer}\n")
    
    # 5. 交互模式
    interactive_demo(vector_store, llm_client)
    
    print("\n✅ RAG 查询完成！接下来可以进行 Chroma vs Faiss 的性能对比。")
