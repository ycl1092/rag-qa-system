"""
====================================================================
模块 7：完整 RAG 智能问答系统集成
====================================================================

整合全部技术点：文档分块 -> Embedding + Chroma -> RAG检索 -> Faiss优化 -> 对话记忆
"""

import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Config, LLMClient, load_sample_products, create_documents, get_vector_store, SimpleConversationMemory, timer
from langchain_core.documents import Document


class RAGSystem:
    """完整 RAG 系统，整合简历中所有技术点"""
    
    BACKEND_CHROMA = "chroma"
    BACKEND_FAISS = "faiss"
    
    def __init__(self, config: dict = None):
        self.config = config or Config.load()
        self.llm = LLMClient(self.config)
        self.memory = SimpleConversationMemory()
        self.last_product = None
        self.k = int(self.config.get("RETRIEVAL_TOP_K", "3"))
        self.current_backend = self.BACKEND_CHROMA
        
        print("初始化 RAG 系统...")
        persist_dir = self.config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.vector_store = get_vector_store(persist_dir)
        print(f"  Chroma 加载完成 ({self.vector_store._collection.count()} 个文档块)")
        
        self._vectors = None
        self._metadatas = None
        self._faiss_index = None
        self._id_to_meta = {}
        print("  RAG 系统初始化完成！")
    
    def _init_faiss(self):
        import faiss
        print("初始化 Faiss IVF 索引...")
        if self._vectors is None:
            self._load_vectors_from_chroma()
        
        dimension = self._vectors.shape[1]
        nlist = max(1, min(int(4 * np.sqrt(len(self._vectors))), len(self._vectors) // 10))
        
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        
        start = time.perf_counter()
        index.train(self._vectors)
        print(f"  Faiss 训练完成 (nlist={nlist}, 耗时{time.perf_counter()-start:.2f}s)")
        
        index.add(self._vectors)
        index.nprobe = min(nlist, 10)
        self._faiss_index = index
        
        index_path = self.config.get("FAISS_INDEX_PATH", "./data/faiss_index/ivf.index")
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        import faiss as f
        f.write_index(index, index_path)
        print(f"  Faiss 索引已保存")
    
    def _load_vectors_from_chroma(self):
        collection = self.vector_store._collection
        results = collection.get(include=["embeddings", "metadatas", "documents"])
        self._vectors = np.array(results["embeddings"], dtype=np.float32)
        for i, (meta, doc) in enumerate(zip(results["metadatas"], results["documents"])):
            meta["_content"] = doc
            self._id_to_meta[i] = meta
        print(f"  从 Chroma 提取 {len(self._vectors)} 个向量")
    
    def switch_backend(self, backend: str):
        if backend not in (self.BACKEND_CHROMA, self.BACKEND_FAISS):
            raise ValueError(f"不支持的后端: {backend}")
        if backend == self.BACKEND_FAISS and self._faiss_index is None:
            self._init_faiss()
        self.current_backend = backend
        print(f"切换到 {backend.upper()} 检索后端")
    
    def _retrieve(self, query: str) -> list:
        if self.current_backend == self.BACKEND_FAISS:
            return self._retrieve_faiss(query)
        return self.vector_store.similarity_search_with_score(query, k=self.k)
    
    def _retrieve_faiss(self, query: str) -> list:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
        q_vec = model.encode(query).astype(np.float32)
        q_vec = q_vec / np.linalg.norm(q_vec)
        distances, indices = self._faiss_index.search(q_vec.reshape(1, -1), self.k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx in self._id_to_meta:
                meta = self._id_to_meta[idx]
                doc = Document(
                    page_content=meta.get("_content", ""),
                    metadata={k: v for k, v in meta.items() if k != "_content"},
                )
                results.append((doc, float(distances[0][i])))
        return results
    
    def _rewrite_query(self, query: str) -> str:
        pronouns = ["它", "这个", "那个", "该商品", "该产品"]
        if any(p in query for p in pronouns) and self.last_product:
            rewritten = query
            for p in pronouns:
                rewritten = rewritten.replace(p, self.last_product)
            if rewritten != query:
                print(f"  [Query 改写] '{query}' -> '{rewritten}'")
                return rewritten
        return query
    
    def _build_prompt(self, query: str, results: list) -> list:
        context_parts = []
        for doc, score in results:
            context_parts.append(f"[来源: {doc.metadata.get('product_name', '未知')}]\n{doc.page_content}")
        context_text = "\n\n---\n\n".join(context_parts)
        history_text = self.memory.get_history() or "(无历史)"
        
        system = """你是一位专业的电商客服助手，根据产品说明书信息准确回答顾客问题。
规则: 1)仅根据上下文回答 2)未找到相关信息时如实说明 3)结合对话历史理解指代"""
        
        user = f"""【对话历史】
{history_text}

【相关信息】
{context_text}

【当前问题】
{query}

请给出专业回答:"""
        
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    
    def query(self, user_input: str) -> str:
        print(f"\n{'='*60}")
        print(f"用户: {user_input}")
        print(f"{'='*60}")
        
        query = self._rewrite_query(user_input)
        
        print(f"使用 [{self.current_backend.upper()}] 检索...")
        start = time.perf_counter()
        results = self._retrieve(query)
        search_time = time.perf_counter() - start
        print(f"  检索到 {len(results)} 个片段 (耗时 {search_time*1000:.1f}ms)")
        
        for doc, _ in results:
            if doc.metadata.get("product_name"):
                self.last_product = doc.metadata["product_name"]
                break
        
        messages = self._build_prompt(query, results)
        
        print("LLM 生成回答...")
        start = time.perf_counter()
        answer = self.llm.chat(messages)
        gen_time = time.perf_counter() - start
        print(f"  生成完成 (耗时 {gen_time*1000:.1f}ms)")
        
        self.memory.save_context(user_input, answer)
        print(f"  总耗时: {(search_time+gen_time)*1000:.1f}ms")
        
        return answer
    
    def batch_test(self, queries: list):
        print(f"\n{'='*60}")
        print("批量测试")
        print(f"{'='*60}")
        for i, q in enumerate(queries):
            print(f"\n{'─'*60}")
            print(f"问题 {i+1}/{len(queries)}")
            answer = self.query(q)
            print(f"\n回答: {answer}")
    
    def show_info(self):
        print(f"\n{'='*60}")
        print("系统信息")
        print(f"{'='*60}")
        print(f"  检索后端: {self.current_backend.upper()}")
        print(f"  LLM 模式: {'Mock' if self.llm.is_mock else 'Real (API)'}")
        print(f"  LLM 模型: {self.llm.model}")
        print(f"  检索 Top-K: {self.k}")
        print(f"  Embedding: BAAI/bge-small-zh-v1.5 (512维)")
        print(f"  记忆: SimpleConversationMemory ({self.memory.count}轮)")
        print(f"  文档块总数: {self.vector_store._collection.count()}")


def main():
    print("=" * 70)
    print("电商智能客服 RAG 系统 - 完整演示")
    print("=" * 70)
    print()
    
    # Step 1: 文档加载与分块
    print("[步骤 1] 文档加载与智能分块")
    products = load_sample_products()
    documents = create_documents(products)
    input("按回车继续...\n")
    
    # Step 2: 向量化 + Chroma 存储
    print("[步骤 2] HuggingFace Embedding + Chroma 存储")
    config = Config.load()
    persist_dir = config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma.from_documents(
        documents=documents, embedding=embeddings,
        persist_directory=persist_dir, collection_name="product_manuals",
    )
    print(f"  向量化完成，{len(documents)} 个文档块已存入 Chroma")
    input("按回车继续...\n")
    
    # Step 3: RAG 系统初始化
    print("[步骤 3] 初始化 RAG 系统")
    rag = RAGSystem(config)
    rag.show_info()
    input("按回车继续...\n")
    
    # Step 4: Chroma RAG 测试
    print("[步骤 4] Chroma 基础 RAG 测试")
    rag.batch_test([
        "空气净化器的滤芯多久换一次？",
        "飞利浦电动牙刷有几种清洁模式？",
    ])
    input("按回车继续...\n")
    
    # Step 5: 多轮对话（BufferMemory）
    print("[步骤 5] 多轮对话测试")
    rag.batch_test([
        "索尼WH-1000XM5耳机的续航怎么样？",
        "它支持快充吗？",
        "它有几个麦克风？",
    ])
    input("按回车继续...\n")
    
    # Step 6: Faiss IVF
    print("[步骤 6] 切换到 Faiss IVF 高速检索")
    rag.switch_backend("faiss")
    rag.batch_test([
        "SK-II神仙水的主要成分是什么？",
        "大疆Mini 4 Pro的重量是多少？",
    ])
    input("按回车继续...\n")
    
    # Step 7: 性能对比摘要
    print("[步骤 7] 性能对比摘要")
    print(f"\n{'─'*60}")
    print("Chroma vs Faiss IVF (百万级向量)")
    print(f"{'─'*60}")
    print("  运行 src/04_chroma_vs_faiss_benchmark.py 获取精确基准数据")
    
    print(f"\n{'='*60}")
    print("演示完成！")
    print(f"{'='*60}")
    print("项目文件:")
    print("  src/utils.py              - 工具函数 & 配置 & 对话记忆")
    print("  src/01_document_pipeline  - 文档分块演示")
    print("  src/02_embedding...       - Embedding + Chroma")
    print("  src/03_basic_rag          - RAG 查询")
    print("  src/04_chroma_vs_faiss... - 性能对比")
    print("  src/05_faiss_optimization - Faiss 深度调优")
    print("  src/06_conversation...    - 对话记忆")
    print("  src/07_full_system        - 完整系统")
    print("  data/sample_products.json - 12个电商产品说明书")
    print("  .env.template             - API Key 配置")


if __name__ == "__main__":
    main()
