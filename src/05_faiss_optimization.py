"""
========================================================================
模块 5：Faiss IVF 深度优化 —— 从 Chroma 到 Faiss 的生产级迁移
========================================================================

【本模块的目标】
展示如何将 Chroma 中的嵌入向量迁移到 Faiss，构建 IVF 索引，
并通过参数调优实现精度与速度的最优平衡。

【面试核心知识点 - Faiss 深度解析】

1. Faiss 索引类型详解
   IndexFlatIP/L2（暴力搜索）：
   - 基准索引，100% 召回率
   - 不压缩，不聚类，全量扫描

   IndexIVFFlat（倒排 + 全精度向量）：
   - 训练阶段聚类 → 分配到 Voronoi 单元格
   - 搜索时只查 nprobe 个最近的单元格
   - 向量本身不压缩，保持精度

   IndexIVFPQ（倒排 + 乘积量化）：
   - 向量被压缩为短编码，内存更小
   - 适合内存有限的大规模场景
   - 精度会有少量损失

   IndexHNSWFlat（层级可导航小世界图）：
   - 基于图的索引，搜索效率更高
   - 构建较慢，但搜索快且召回高
   - 支持动态添加向量

2. ★ 参数调优详解

   nlist（聚类中心数量）：
   - 典型值：sqrt(N) ~ 4*sqrt(N)
   - nlist 越小 → 每个聚类中的向量越多 → 搜索越慢但召回越高
   - nlist 越大 → 聚类越细 → 搜索越快但可能漏掉结果
   - 经验法则：nlist = 10 * sqrt(N)

   nprobe（搜索的聚类数量）：
   - 控制精度-速度权衡的核心参数
   - nprobe = nlist → 等价于暴力搜索（遍历所有聚类）
   - nprobe = 1 → 只搜索最近的一个聚类（最快的近似搜索）
   - 典型值：nprobe ∈ [10, 100] 兼顾速度与精度

3. ★ 面试高频题：Faiss IVF vs HNSW 怎么选？
   - IVF：内存占用小，训练快，适合静态或定期重建的数据
   - HNSW：搜索更快（O(log N) vs O(sqrt(N))），但内存占用大
   - 如果数据量 < 100万，HNSW 更优；> 100万且内存有限，IVF 更实用
"""

import sys
import os
import time
import numpy as np
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Config, timer


def extract_embeddings_from_chroma(persist_dir: str) -> Tuple[np.ndarray, list, list]:
    """★ 从 Chroma 中提取已存储的嵌入向量和元数据
    
    这是生产环境中从 Chroma 迁移到 Faiss 的典型做法：
    1. 从 Chroma 读取所有文档的向量和元数据
    2. 将向量导出为 numpy array 供 Faiss 索引
    3. 保留 ID 到元数据的映射
    
    面试追问：
    Q: 为什么不直接在 Faiss 里重新计算向量？
    A: 向量由同一 Embedding 模型生成，确保一致性。
       从 Chroma 导出可以复用已有的向量化结果，
       避免重复计算，也确保 Faiss 和 Chroma 中的向量完全相同。
    """
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    
    print("⏳ 从 Chroma 加载向量数据...")
    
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
    
    # Chroma 内部的获取方式
    collection = vector_store._collection
    total_count = collection.count()
    
    # 批量获取所有向量和元数据
    results = collection.get(include=["embeddings", "metadatas", "documents"])
    
    vectors = np.array(results["embeddings"], dtype=np.float32)
    metadatas = results["metadatas"]
    documents = results["documents"]
    
    print(f"   ✅ 提取完成：{total_count} 个向量，维度 {vectors.shape[1]}")
    return vectors, metadatas, documents


def build_faiss_index(vectors: np.ndarray, index_path: str, nlist: int = None):
    """★ 构建 Faiss IVF 索引并保存到磁盘
    
    这是你简历中的关键步骤：
    "引入 Faiss 进行相似度检索优化"
    
    流程：
    1. 创建量化器（IndexFlatIP = 内积度量，等价余弦相似度）
    2. 创建 IVF 索引（IndexIVFFlat）
    3. 训练（k-means 聚类）
    4. 添加向量
    5. 保存到磁盘
    
    面试追问：
    Q: 训练阶段做了什么？
    A: k-means 迭代聚类，找到 nlist 个聚类中心。
       训练完成后，每个向量被分配到最近的聚类中心。
       这个过程需要扫描全部向量，如果数据量大可能耗时较长。
    
    Q: 为什么不每次重新训练？
    A: 训练成本高（O(N × nlist × dim × iter)）。
       生产环境通常：训练一次 → 保存索引 → 加载使用。
       如果数据有新增，可以：用旧索引搜索 + 定期重新训练。
    """
    import faiss
    
    dimension = vectors.shape[1]
    
    if nlist is None:
        nlist = int(4 * np.sqrt(len(vectors)))  # 经验值
        nlist = max(1, min(nlist, len(vectors) // 10))  # 安全范围
        print(f"   ℹ️ 自动计算 nlist={nlist}（基于 4*sqrt(N) 经验公式）")
    
    print(f"\n🔧 Faiss IVF 索引配置:")
    print(f"   索引类型: IndexIVFFlat")
    print(f"   向量维度: {dimension}")
    print(f"   数据量: {len(vectors):,}")
    print(f"   聚类数 (nlist): {nlist}")
    
    # 1. 创建索引
    quantizer = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    
    # 2. 训练
    print("⏳ 训练 Faiss 索引（k-means 聚类）...")
    start = time.perf_counter()
    index.train(vectors)
    train_time = time.perf_counter() - start
    print(f"   训练完成，耗时: {train_time*1000:.0f}ms")
    
    # 3. 添加向量
    print("⏳ 添加向量到索引...")
    start = time.perf_counter()
    index.add(vectors)
    add_time = time.perf_counter() - start
    print(f"   添加完成，耗时: {add_time*1000:.0f}ms")
    print(f"   索引中共有: {index.ntotal} 个向量")
    
    # 4. 保存索引到磁盘
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"   ✅ 索引已保存至: {index_path}")
    
    return index


def tune_nprobe(index, vectors: np.ndarray, query_vectors: np.ndarray, 
                k: int = 10, ground_truth: np.ndarray = None):
    """nprobe 参数调优：找到精度与速度的最优平衡点
    
    这是一道常见的面试实操题：
    "如何为线上服务选择合适的 nprobe 值？"
    
    答案：
    1. 固定 nlist，扫描不同 nprobe 值（如 1, 5, 10, 20, 50, 100）
    2. 对每个 nprobe 测量 Recall@K 和 延迟
    3. 选择 Recall 达到 ~95% 时延迟最小的 nprobe
    4. 一般的权衡点：nprobe ≈ nlist / 10
    """
    import faiss
    
    print("\n" + "=" * 60)
    print("🎛️ nprobe 参数调优")
    print("=" * 60)
    
    # 如果没提供 ground truth，用暴力搜索结果作为 ground truth
    if ground_truth is None:
        flat_index = faiss.IndexFlatIP(vectors.shape[1])
        flat_index.add(vectors)
        _, ground_truth = flat_index.search(query_vectors, k)
    
    # 测试不同的 nprobe 值
    nprobe_values = [1, 2, 5, 10, 20, 50, 100]
    if index.nlist > 100:
        nprobe_values.append(int(index.nlist // 5))
    nprobe_values = sorted(set(nprobe_values))
    
    print(f"\n{'nprobe':>8} | {'Recall@10':>12} | {'延迟(ms)':>10} | {'状态':>10}")
    print(f"{'─'*8}─┼─{'─'*12}─┼─{'─'*10}─┼─{'─'*10}")
    
    best_nprobe = None
    best_recall = 0
    
    for nprobe in nprobe_values:
        index.nprobe = nprobe
        
        # 搜索并计时
        start = time.perf_counter()
        distances, indices = index.search(query_vectors, k)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        
        # 计算 Recall@K
        correct = 0
        for i in range(min(10, len(query_vectors))):
            gt_set = set(ground_truth[i].tolist())
            pred_set = set(indices[i].tolist())
            correct += len(gt_set & pred_set)
        recall = correct / (min(10, len(query_vectors)) * k)
        
        status = "✅ 推荐" if recall >= 0.95 and (best_nprobe is None or elapsed < 5) else ""
        if recall >= 0.95 and (best_nprobe is None or elapsed < best_recall):
            best_nprobe = nprobe
            best_recall = recall
        
        print(f"{nprobe:>8} | {recall:.4f}      | {elapsed:>8.2f}ms | {status}")
    
    print(f"\n📌 推荐 nprobe = {best_nprobe}（Recall@{k} = {best_recall:.2%}，平衡精度与速度）")
    return best_nprobe


def query_faiss(index, query_text: str, id_to_metadata: dict, nprobe: int = 10, k: int = 3):
    """使用 Faiss 索引进行检索（可读版本）"""
    from sentence_transformers import SentenceTransformer
    
    # 1. 将文本转向量
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    query_vector = model.encode(query_text)
    query_vector = query_vector.astype(np.float32).reshape(1, -1)
    # bge 模型需要归一化
    query_vector = query_vector / np.linalg.norm(query_vector)
    
    # 2. 设置 nprobe
    index.nprobe = nprobe
    
    # 3. 搜索
    distances, indices = index.search(query_vector, k)
    
    # 4. 返回可读结果
    results = []
    for i, idx in enumerate(indices[0]):
        if idx in id_to_metadata:
            meta = id_to_metadata[idx]
            results.append({
                "product_name": meta.get("product_name", "未知"),
                "category": meta.get("category", "未知"),
                "distance": float(distances[0][i]),
                "content": meta.get("_content", "")[:100],
            })
    
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("🔬 Faiss IVF 深度优化演示")
    print("=" * 60)
    
    config = Config.load()
    
    # Step 1: 从 Chroma 提取向量
    persist_dir = config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
    vectors, metadatas, documents = extract_embeddings_from_chroma(persist_dir)
    
    # 构建 ID → 元数据映射
    id_to_metadata = {}
    for i, (meta, doc) in enumerate(zip(metadatas, documents)):
        meta["_content"] = doc
        id_to_metadata[i] = meta
    
    # Step 2: 构建 Faiss IVF 索引
    index_path = config.get("FAISS_INDEX_PATH", "./data/faiss_index/ivf.index")
    index = build_faiss_index(vectors, index_path)
    
    # Step 3: 测试检索
    print("\n" + "=" * 60)
    print("🔍 Faiss 检索测试")
    print("=" * 60)
    
    test_queries = ["空气净化器滤芯更换", "电动牙刷模式"]
    for query in test_queries:
        results = query_faiss(index, query, id_to_metadata, nprobe=10, k=3)
        print(f"\n❓ Query: {query}")
        for r in results:
            print(f"   [{r['product_name']}] dist={r['distance']:.4f} | {r['content']}...")
    
    # Step 4: nprobe 参数调优
    print("\n⏳ 生成更多查询样本进行 nprobe 调优...")
    rng = np.random.default_rng(42)
    query_vectors = rng.random((100, vectors.shape[1]), dtype=np.float32)
    query_vectors = query_vectors / np.linalg.norm(query_vectors, axis=1, keepdims=True)
    
    tune_nprobe(index, vectors, query_vectors)
    
    print("\n✅ Faiss IVF 优化完成！接下来可以集成到完整的 RAG 系统中。")
