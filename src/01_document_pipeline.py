"""
====================================================================
模块 1：文档加载与智能分块（Document Loading & Intelligent Chunking）
====================================================================

【本模块的目标】
将原始的商品说明书文档切分成适合检索的文本块（Chunks）。

【面试核心知识点】

1. 为什么需要分块（Chunking）？
   - LLM 的上下文窗口有限（如 GPT-4o-mini 是 128K tokens）
   - 完整的说明书可能很长，直接塞进去会浪费上下文窗口
   - 精细分块后，可以只检索最相关的片段，提高回答质量

2. 分块策略有哪些？
   a) 固定大小分块（Fixed-size）：按固定字符数切分，简单但可能破坏语义
   b) 递归字符分割（RecursiveCharacterTextSplitter）：按段落→句子→词逐级切分，保留语义边界
   c) 语义分块（Semantic Chunking）：检测主题变化点来切分，精度最高但计算量大
   d) 文档结构分块（Markdown/HTML Header Splitter）：利用文档的标题层级结构

3. 关键参数：chunk_size 和 chunk_overlap
   - chunk_size：每个块的最大字符数
   - chunk_overlap：相邻块之间的重叠字符数
   - 为什么需要重叠？避免关键信息恰好被切分在边界上导致丢失
   - 典型设置：chunk_size=300~500，overlap=50~100（取决于文档类型）

4. LangChain 的文本分割器体系
   - TextSplitter（基类）
     ├─ CharacterTextSplitter：按字符数分割
     ├─ RecursiveCharacterTextSplitter ★ 最常用
     ├─ MarkdownHeaderTextSplitter：按 Markdown 标题分割
     ├─ PythonCodeTextSplitter：按 Python 代码结构分割
     └─ SentenceTransformersTokenTextSplitter：按 token 数分割
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_sample_products, create_documents

# LangChain 的文本分割器
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,  # 递归字符分割器 ★ 最常用
    CharacterTextSplitter,           # 基础字符分割器
    MarkdownHeaderTextSplitter,      # Markdown 标题分割器
)

# LangChain 的 Document 数据结构
from langchain_core.documents import Document


def demo_character_splitter(products: list):
    """演示 1：CharacterTextSplitter（基础字符分割器）
    
    工作原理：
    1. 从文档开头开始，每 chunk_size 个字符切一刀
    2. 如果切分点不是换行符，会回退到上一个换行符
    3. 相邻块之间保留 chunk_overlap 个字符的重叠
    
    缺点：
    - 只在字符级别工作，不了解句子边界
    - 可能把一句话切成两半，破坏语义完整性
    """
    print("\n" + "=" * 60)
    print("📘 CharacterTextSplitter 演示")
    print("=" * 60)
    
    splitter = CharacterTextSplitter(
        separator="\n",          # 以换行符为分隔符
        chunk_size=200,          # 每块最多200字符
        chunk_overlap=30,        # 块之间重叠30字符
        length_function=len,     # 字符数计算函数
    )
    
    # 取第一个商品做示例
    product = products[1]  # 戴森吸尘器，内容较长
    text = f"# {product['product_name']}\n\n{product['manual']}"
    
    chunks = splitter.split_text(text)
    print(f"✂️ 切分成 {len(chunks)} 个文本块\n")
    for i, chunk in enumerate(chunks[:3]):  # 只显示前3块
        print(f"  ── Chunk {i+1} ({len(chunk)} 字符) ──")
        print(f"  {chunk[:120]}...")
        print()


def demo_recursive_splitter(products: list):
    """演示 2：RecursiveCharacterTextSplitter（递归字符分割器）★ 核心推荐
    
    ===== 面试必问 =====
    
    Q: 为什么 RecursiveCharacterTextSplitter 是默认选择？
    A: 因为它采用"层次化分割"策略：
       Level 1: 先尝试按 "\n\n"（段落）分割
       Level 2: 如果块太大，按 "\n"（行）分割
       Level 3: 如果还大，按 "。"（句号，中文句子边界）分割  
       Level 4: 最后退化为按字符分割
       
       这种"由粗到细"的策略保证了：
       - 尽可能保留语义完整段落
       - 只有在不得已时才破坏句子
       - 比固定大小分割更智能
    
    Q: chunk_size 和 chunk_overlap 怎么设？
    A: 没有标准答案，取决于具体情况：
       - 中文通常 200-500 字符（因为中文信息密度更高）
       - 英文通常 300-1000 token
       - overlap 通常为 chunk_size 的 10-20%
       - 需要根据实际检索效果调优（后面会演示）
    """
    print("\n" + "=" * 60)
    print("📗 RecursiveCharacterTextSplitter 演示 ★ 核心")
    print("=" * 60)
    
    # ★ 这是你的简历中使用的核心分块策略
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,          # 目标块大小：300 字符
        chunk_overlap=50,        # 块间重叠：50 字符
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],  # ★ 中文优化的分隔符层级
        # separators 参数是"尝试顺序"：
        # 1. 先试双换行（段落边界）
        # 2. 再试单换行（行边界）
        # 3. 然后是句号等（句子边界）
        # 4. 最后是空格和空字符（词/字符级别）
    )
    
    # 将所有商品说明书合并处理，模拟一个大数据集
    all_texts = []
    for p in products:
        all_texts.append(f"# {p['product_name']}\n{p['manual']}")
    
    full_text = "\n\n".join(all_texts)
    chunks = splitter.split_text(full_text)
    
    print(f"✂️ {len(products)} 个商品 → {len(chunks)} 个文本块")
    
    # 统计块大小分布
    sizes = [len(c) for c in chunks]
    print(f"📊 块大小分布：最小={min(sizes)}字符，最大={max(sizes)}字符，平均={sum(sizes)//len(sizes)}字符\n")
    
    # 展示几个有代表性的块
    for i in range(min(5, len(chunks))):
        print(f"  ── Chunk {i+1} ({len(chunks[i])} 字符) ──")
        print(f"  {chunks[i][:150]}...")
        print()


def demo_markdown_splitter():
    """演示 3：MarkdownHeaderTextSplitter（按文档结构分割）
    
    适用场景：
    - 文档有明确的标题层级结构（如产品说明书都有 "一、产品概述" "二、安装使用"）
    - 需要保留上下文标题信息
    
    优势：
    - 切分结果天然按章节组织，语义完整
    - 可以保留标题元数据，检索时知道来自哪个章节
    """
    print("\n" + "=" * 60)
    print("📙 MarkdownHeaderTextSplitter 演示（按文档结构分割）")
    print("=" * 60)
    
    markdown_doc = """# 小米空气净化器4 Pro
    
    ## 一、产品概述
    
    小米空气净化器4 Pro适用于28-48㎡空间，颗粒物CADR值达500m³/h。
    
    ## 二、安装与使用
    
    1. 拆开包装取出净化器主机和滤芯。
    2. 打开后盖将滤芯放入。
    
    ### 2.1 首次使用
    
    首次使用建议在最大风速下运行30分钟以激活滤芯。
    
    ## 三、产品参数
    
    - 尺寸：310×310×763mm
    - 净重：约9.6kg
    """
    
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "标题1"),
            ("##", "标题2"),
            ("###", "标题3"),
        ]
    )
    
    chunks = splitter.split_text(markdown_doc)
    print(f"✂️ 按标题结构切分成 {len(chunks)} 个块\n")
    for i, chunk in enumerate(chunks):
        print(f"  ── Chunk {i+1} ──")
        print(f"  元数据: {chunk.metadata}")
        print(f"  内容: {chunk.page_content.strip()[:100]}...")
        print()


def _create_documents_demo(products: list, chunk_size: int = 300, chunk_overlap: int = 50) -> list:
    """★ 最终使用的分块函数
    
    这是你简历中描述的核心分块逻辑：
    "使用 LangChain 实现商品说明书文档的智能分块"
    
    会将每个商品的分块结果保存为 LangChain Document 对象，
    并附带元数据（商品ID、名称、分类），方便后续检索时过滤。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    )
    
    all_documents = []
    
    for product in products:
        # 拼接商品名称和说明书内容
        text = f"商品名称：{product['product_name']}\n\n{product['manual']}"
        
        # 切分
        chunks = splitter.split_text(text)
        
        # 将每个块包装成 Document 对象（LangChain 的标准数据格式）
        for chunk_text in chunks:
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "product_id": product["product_id"],
                    "product_name": product["product_name"],
                    "category": product["category"],
                }
            )
            all_documents.append(doc)
    
    print(f"\n📦 最终生成 {len(all_documents)} 个带元数据的 Document")
    return all_documents


if __name__ == "__main__":
    print("=" * 60)
    print("🔍 文档加载与智能分块 - 完整演示")
    print("=" * 60)
    
    # Step 1: 加载数据
    products = load_sample_products()
    
    # Step 2: 对比三种分块策略
    demo_character_splitter(products)
    demo_recursive_splitter(products)
    demo_markdown_splitter()
    
    # Step 3: 最终使用 RecursiveCharacterTextSplitter 生成可用的 Document 列表
    print("\n" + "=" * 60)
    print("★★ 最终选用的分块方案：RecursiveCharacterTextSplitter")
    print("=" * 60)
    
    documents = create_documents(products)
    
    # 展示元数据
    print("\n📋 元数据示例（前3个 Document）：")
    for doc in documents[:3]:
        print(f"  Product: {doc.metadata['product_name']} | 长度: {len(doc.page_content)}字符")
        print(f"  内容预览: {doc.page_content[:80]}...")
        print()
    
    print("✅ 文档加载与分块完成！接下来可以进入 Embedding + 向量存储阶段。")
