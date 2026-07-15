"""
========================================
RAG 智能问答系统 - 工具函数模块
========================================

★ 面试重点：本项目所有核心工具函数均自包含，不依赖即将废弃的 langchain-community
"""

import os
import json
import time
import functools
import re
from typing import Optional, Tuple, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── 配置管理 ──

class Config:
    DEFAULTS = {
        "OPENAI_API_KEY": "",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "EMBEDDING_MODEL": "BAAI/bge-small-zh-v1.5",
        "CHROMA_PERSIST_DIR": "./data/chroma_db",
        "FAISS_INDEX_PATH": "./data/faiss_index",
        "OPENAI_MODEL": "gpt-4o-mini",
        "CHUNK_SIZE": "300",
        "CHUNK_OVERLAP": "50",
    }
    
    @classmethod
    def load(cls, env_file: str = ".env") -> dict:
        config = dict(cls.DEFAULTS)
        env_path = env_file if os.path.exists(env_file) else \
                   os.path.join(os.path.dirname(__file__), "..", env_file)
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key, value = key.strip(), value.strip().strip("\"'")
                    config[key] = value
        for key in config:
            env_val = os.environ.get(key)
            if env_val is not None:
                config[key] = env_val
        return config


# ── LLM 客户端 ──

class LLMClient:
    def __init__(self, config: dict):
        self.config = config
        self.api_key = config.get("OPENAI_API_KEY", "")
        self.base_url = config.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = config.get("OPENAI_MODEL", "gpt-4o-mini")
        self.is_mock = not self.api_key or "sk-" not in self.api_key or "your-api" in self.api_key
        
        if not self.is_mock:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            self.client = None
            print("[LLMClient] 使用 Mock 模式（未检测到有效 API Key）")
            print("   -> 如需真实调用，请在 .env 中配置 OPENAI_API_KEY\n")
    
    def chat(self, messages: list, temperature: float = 0.7) -> str:
        if not self.is_mock:
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"WARNING: API 调用失败: {e} -> 降级到 Mock 模式\n")
                self.is_mock = True
        
        last_msg = messages[-1]["content"] if messages else ""
        return self._mock_response(last_msg)
    
    def _mock_response(self, query: str) -> str:
        mock_map = {
            "空气净化器": "根据产品说明书，小米空气净化器4 Pro适用于28-48平米空间，颗粒物CADR值500m3/h。滤芯建议每6-12个月更换一次，当指示灯变红时为更换提示。",
            "电动牙刷": "飞利浦Sonicare钻石智能电动牙刷HX9996共有5种模式：清洁、美白、护龈、敏感和深度清洁模式。",
            "耳机": "索尼WH-1000XM5降噪耳机采用双芯片降噪系统，降噪开启后续航30小时，支持快充（充电3分钟使用3小时）。",
        }
        for kw, resp in mock_map.items():
            if kw in query:
                return resp
        return f"（Mock 回答）根据相关产品信息：[{query[:50]}]（配置 API Key 后可获得真实回答）"


# ── 计时器 ──

def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[timer] [{func.__name__}] 耗时: {elapsed:.4f} 秒")
        return result
    return wrapper


# ── 数据加载 ──

def load_sample_products(data_path: str = None) -> list:
    if data_path is None:
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_products.json")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        products = json.load(f)
    print(f"加载了 {len(products)} 个商品说明书")
    for p in products:
        print(f"   |-- {p['product_id']}: {p['product_name']} [{p['category']}]")
    return products


# ── 文档分块（核心函数） ──

def create_documents(products: list, chunk_size: int = 300, chunk_overlap: int = 50) -> list:
    """
    使用 LangChain RecursiveCharacterTextSplitter 实现文档智能分块。
    
    策略说明（面试常问）：
    - chunk_size=300: 每个块约300字符（对应中文约300 token），加上overlap和prompt模板后，
      3个检索块约1500 token，加上历史和 system prompt，整体 < 3000 token，
      对 GPT-4o-mini 的 128K 窗口来说高效且够用。
    - chunk_overlap=50: 避免关键信息被切分边界"一刀两断"。
    - separators层级: ["\\n\\n", "\\n", "。" , "！" , "？" , "，" , " ", ""]
      由粗到细，优先保持段落完整 -> 句子完整 -> 最后才按字符切。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    )
    
    all_documents = []
    for product in products:
        text = f"商品名称：{product['product_name']}\n\n{product['manual']}"
        chunks = splitter.split_text(text)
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
    
    print(f"\n生成 {len(all_documents)} 个 Document（每块约 {chunk_size} 字符，重叠 {chunk_overlap} 字符）")
    return all_documents


# ── 向量存储 ──

def get_vector_store(persist_dir: str):
    """加载或创建 Chroma 向量存储"""
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    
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
    
    return vector_store


# ── ★ 自定义对话记忆（面试加分：替换依赖 langchain-community） ──

class SimpleConversationMemory:
    """
    ★ 自定义简易对话记忆模块
    
    这是你简历中"设计简易对话记忆模块（BufferMemory）"的完整实现。
    
    为什么自己实现而不是用 LangChain 的 BufferMemory？
    - langchain-community 已停止维护，不保证未来兼容
    - 自己实现更能体现底层理解（面试加分！）
    - 核心逻辑很简单：存消息 + 拼字符串
    
    原理：
    1. messages 列表存储所有对话历史
    2. 每次 query 时将历史拼接到 prompt 中
    3. save_context 将新的一轮对话追加到列表
    
    对比 LangChain 的 BufferMemory：
    - 本实现：~30行代码，完全可控
    - LangChain: 200+行代码（含序列化/持久化/多模态支持）
    - 功能等价：对文本对话场景 100% 覆盖
    """
    
    def __init__(self):
        self.messages = []  # [(user_input, assistant_response), ...]
    
    def save_context(self, user_input: str, assistant_response: str):
        """保存一轮对话上下文"""
        self.messages.append((user_input, assistant_response))
    
    def get_history(self, max_rounds: int = 10) -> str:
        """将历史对话格式化为文本
        
        Args:
            max_rounds: 最多保留最近几轮对话（防止 token 溢出）
                        面试追问：这里就是"滑动窗口"思想
        """
        if not self.messages:
            return ""
        
        # 只取最近 max_rounds 轮
        recent = self.messages[-max_rounds:]
        
        lines = []
        for user_msg, assistant_msg in recent:
            lines.append(f"用户: {user_msg}")
            lines.append(f"AI: {assistant_msg}")
        
        return "\n".join(lines)
    
    def get_history_messages(self) -> list:
        """返回历史消息列表（兼容 OpenAI API 的消息格式）"""
        history = []
        for user_msg, assistant_msg in self.messages:
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": assistant_msg})
        return history
    
    def clear(self):
        """清空对话记忆"""
        self.messages = []
    
    @property
    def count(self) -> int:
        return len(self.messages)


# ── 检索结果展示 ──

def format_search_results(results, k: int = 3) -> str:
    """格式化检索结果"""
    lines = []
    for i, (doc, score) in enumerate(results):
        name = doc.metadata.get("product_name", "未知")
        content = doc.page_content[:100].replace("\n", " ")
        lines.append(f"  [{i+1}] {name} (score={score:.4f})")
        lines.append(f"       {content}...")
    return "\n".join(lines)
