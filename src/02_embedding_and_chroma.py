"""
====================================================================
模块 2：Embedding + Chroma 向量存储
====================================================================

【本模块的目标】
将上一步切分的文本块转化为向量，存入 Chroma 向量数据库。

【面试核心知识点】

1. 什么是 Embedding（嵌入/向量化）？
   - 将文本转换为固定长度的浮点数向量
   - 语义相近的文本在向量空间中也相近（余弦相似度高）
   - 本质是"将语义转化为可计算的数字"

2. Embedding 模型怎么选？
   ★ BAAI/bge-small-zh-v1.5：北京智源研究院出品，512维，中文语义理解强
   - shibing624/text2vec-base-chinese：768维，中文效果很好但更重
   - paraphrase-multilingual-MiniLM-L12-v2：多语言，384维，通用场景
   
   选择 bge-small-zh-v1.5 的理由：
   - 维度适中（512），平衡了存储成本和检索精度
   - 专为中文优化（电商场景是中文）
   - 支持语义搜索和向量计算

3. 为什么用 Chroma？
   - 轻量级：无需部署，本地运行
   - 开箱即用：几行代码就能搭建向量检索
   - 集成方便：LangChain 直接支持
   - 持久化：数据可保存到磁盘，重启不丢失
   
   局限性（后面会用 Faiss 解决）：
   - 默认是暴力搜索（全部扫描），大数据量下性能差
   - 缺少高级索引结构（如 IVF、HNSW）

4. 相似度度量方式
   - 余弦相似度（Cosine）：衡量方向一致性，范围 [-1, 1]
   - 欧氏距离（L2）：衡量空间距离
   - 内积（IP）：常用于 Faiss
   bge 模型默认使用余弦相似度
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Config, load_sample_products
from utils import create_documents

from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


class LocalHuggingFaceEmbeddings(HuggingFaceEmbeddings):
    """封装 HuggingFace Embeddings 供 LangChain 使用
    
    LangChain 的 HuggingFaceEmbeddings 会自动下载模型并管理生命周期。
    
    面试追问：
    Q: Embeddings 接口的作用？
    A: LangChain 定义了统一的 Embeddings 抽象，任何嵌入模型（OpenAI、HuggingFace、
       Cohere 等）只要实现 embed_query 和 embed_documents 方法就能无缝集成。
       这使得我们在不修改检索逻辑的情况下，随时切换底层嵌入模型。
    """
    pass


def test_embedding_basics():
    """测试 Embedding 基础功能
    
    演示 Embedding 的语义捕获能力：
    - 相似句子 → 高相似度
    - 不同含义句子 → 低相似度
    """
    print("=" * 60)
    print("🔬 Embedding 基础测试")
    print("=" * 60)
    
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    
    sentences = [
        "空气净化器滤芯多久换一次？",
        "空气净化器换滤芯的频率是多少？",
        "这台手机多少钱？",
    ]
    
    embeddings = model.encode(sentences)
    print(f"📐 向量维度: {embeddings.shape[1]}")
    print(f"📊 向量形状: {embeddings.shape}\n")
    
    # 计算余弦相似度
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(embeddings)
    
    print("📈 余弦相似度矩阵：")
    print(f"  句子1 vs 句子2（语义相近）: {sim_matrix[0][1]:.4f}  ← 应该很高")
    print(f"  句子1 vs 句子3（语义不同）: {sim_matrix[0][2]:.4f}  ← 应该很低")
    print(f"  句子2 vs 句子3（语义不同）: {sim_matrix[1][2]:.4f}  ← 应该很低\n")
    
    # ★ 面试高频题：Embedding 为什么能捕捉语义？
    print("📖 原理解释：")
    print("  Embedding 模型通过海量语料训练，学习到词的上下文关系。")
    print("  '滤芯多久换'和'换滤芯频率'虽然用词不同，但上下文相似，")
    print("  所以模型把它们映射到了相近的向量空间位置。")
    print()


def build_chroma_store(documents: list, persist_dir: str = "./data/chroma_db") -> Chroma:
    """★ 核心函数：构建 Chroma 向量存储
    
    这是你简历中描述的流程：
    "通过 HuggingFace Embedding 模型向量化后存入 Chroma 数据库"
    
    流程：
    1. 加载 HuggingFace Embedding 模型
    2. 将 Document 列表通过 Embedding 模型转为向量
    3. 存入 Chroma 数据库（自动创建索引）
    4. 持久化到磁盘
    
    Chroma 底层做了什么：
    - 每调用 add_documents，自动计算每个 Document 的向量
    - 使用 annoy 库建立近似最近邻索引
    - 默认使用余弦距离作为相似度度量
    - 数据写入 parquet 文件存储在 persist_dir 中
    """
    print("\n" + "=" * 60)
    print("🗄️ 构建 Chroma 向量数据库")
    print("=" * 60)
    
    # 1. 加载 Embedding 模型
    print("⏳ 加载 Embedding 模型: BAAI/bge-small-zh-v1.5...")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "cpu"},
        # 注意：默认使用 cosine 相似度，bge 模型建议使用
        encode_kwargs={"normalize_embeddings": True},  # ★ bge 模型需要归一化
    )
    print("✅ Embedding 模型加载完成\n")
    
    # 2. 创建 Chroma 实例
    print(f"⏳ 正在向量化并存入 Chroma（共 {len(documents)} 个文档块）...")
    
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,  # ★ 持久化到磁盘的关键参数
        collection_name="product_manuals",
    )
    
    print(f"✅ Chroma 存储完成，持久化位置: {persist_dir}")
    print(f"   Collection 名称: product_manuals")
    print(f"   向量维度: 512\n")
    
    return vector_store


def test_retrieval(vector_store: Chroma):
    """测试 Chroma 检索效果"""
    print("=" * 60)
    print("🔍 Chroma 检索测试")
    print("=" * 60)
    
    test_queries = [
        "空气净化器滤芯怎么更换？",
        "电动牙刷有哪些模式？",
        "耳机续航多久？能用多长时间？",
    ]
    
    for query in test_queries:
        print(f"\n❓ 问题: {query}")
        
        # similarity_search 返回最相似的 k 个 Document
        results = vector_store.similarity_search(query, k=2)
        
        print(f"📋 检索到 {len(results)} 个相关片段:")
        for i, doc in enumerate(results):
            print(f"\n   Result {i+1} [{doc.metadata['product_name']}]")
            print(f"   {doc.page_content[:150]}...")
        
        # 面试追问：similarity_search_with_score 可以查看相似度分数
        results_with_score = vector_store.similarity_search_with_score(query, k=2)
        print(f"\n   📊 相似度分数:")
        for i, (doc, score) in enumerate(results_with_score):
            print(f"      Result {i+1}: score={score:.4f}（越小越相似）")


if __name__ == "__main__":
    print("=" * 60)
    print("🔬 Embedding + Chroma 向量存储 - 完整演示")
    print("=" * 60)
    
    # 1. Embedding 基础测试
    test_embedding_basics()
    
    # 2. 加载数据并分块
    products = load_sample_products()
    documents = create_documents(products)
    
    # 3. 构建 Chroma 存储
    config = Config.load()
    persist_dir = config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
    vector_store = build_chroma_store(documents, persist_dir)
    
    # 4. 测试检索效果
    test_retrieval(vector_store)
    
    print("\n✅ Embedding + Chroma 存储阶段完成！接下来可以构建 RAG 查询系统。")
