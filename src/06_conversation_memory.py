"""
====================================================================
模块 6：对话记忆模块（Custom Conversation Memory）
====================================================================

【面试核心知识点】
使用自实现的 SimpleConversationMemory 替代已废弃的 langchain-community。
自己实现记忆模块不仅避免了依赖问题，更能展现底层理解能力。
"""

import re
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Config, LLMClient, SimpleConversationMemory, get_vector_store


class RAGWithMemory:
    """带对话记忆的 RAG 系统
    使用自定义 SimpleConversationMemory（面试加分：避免依赖已弃用的 langchain-community）
    """
    
    def __init__(self, vector_store, llm_client: LLMClient):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.memory = SimpleConversationMemory()
        self.k = 3
        self.last_product_context = None
    
    def _rewrite_query(self, query: str) -> str:
        """Query Rewriting: 处理代词指代（"它" -> 商品名）
        面试加分点：让多轮对话中的检索更准确
        """
        pronouns = ["它", "这个", "那个", "该"]
        has_pronoun = any(p in query for p in pronouns)
        if has_pronoun and self.last_product_context:
            rewritten = query
            for p in pronouns:
                rewritten = rewritten.replace(p, self.last_product_context)
            if rewritten != query:
                print(f"   [Query 改写] '{query}' -> '{rewritten}'")
                return rewritten
        return query
    
    def _extract_product_name(self, text: str) -> str:
        match = re.search(r"商品名称[：:](.+?)(?:\n|$)", text)
        return match.group(1).strip() if match else None
    
    def query(self, user_input: str) -> str:
        print(f"\n{'='*60}")
        print(f"用户: {user_input}")
        print(f"{'='*60}")
        
        # Step 1: Query Rewriting
        rewritten = self._rewrite_query(user_input)
        
        # Step 2: Retrieve
        print("检索相关文档...")
        docs = self.vector_store.similarity_search(rewritten, k=self.k)
        
        for doc in docs:
            pname = self._extract_product_name(doc.page_content) or doc.metadata.get("product_name")
            if pname:
                self.last_product_context = pname
                break
        
        # Step 3: Build Prompt with history
        context_text = "\n\n---\n\n".join([
            f"[来源: {doc.metadata.get('product_name', '未知')}]\n{doc.page_content}"
            for doc in docs
        ])
        history_text = self.memory.get_history() or "(无历史对话)"
        
        messages = [
            {"role": "system", "content": """你是一位专业的电商客服助手，根据产品说明书的信息回答顾客问题。
规则: 1)仅根据上下文回答 2)未找到相关信息时如实说明 3)结合对话历史理解代词指代"""},
            {"role": "user", "content": f"""【对话历史】
{history_text}

【上下文信息】
{context_text}

【当前问题】
{rewritten}

请给出专业回答:"""}
        ]
        
        # Step 4: Generate & save memory
        print("生成回答...")
        answer = self.llm_client.chat(messages)
        self.memory.save_context(user_input, answer)
        
        return answer
    
    def clear_memory(self):
        self.memory.clear()
        self.last_product_context = None
        print("对话记忆已清空")


def demo_multi_turn():
    print("=" * 60)
    print("多轮对话演示（SimpleConversationMemory）")
    print("=" * 60)
    
    config = Config.load()
    llm_client = LLMClient(config)
    persist_dir = config.get("CHROMA_PERSIST_DIR", "./data/chroma_db")
    vector_store = get_vector_store(persist_dir)
    
    rag = RAGWithMemory(vector_store, llm_client)
    
    conversation = [
        "小米空气净化器4 Pro的滤芯多久换一次？",
        "它的功率是多少瓦？",
        "那它适用多大面积的房间？",
        "戴森V15的续航时间是多久？",
        "它和普通吸尘器比有什么优势？",
    ]
    
    for i, user_input in enumerate(conversation):
        print(f"\n{'─'*60}")
        print(f"第 {i+1} 轮对话")
        print(f"{'─'*60}")
        answer = rag.query(user_input)
        print(f"\nAI: {answer}")
        print(f"\n  当前记忆: {rag.memory.count} 轮对话")
    
    print(f"\n{'='*60}")
    print("多轮对话演示完成！")
    print("可以看到：第2、3轮用'它'指代小米净化器，第5轮用'它'指代戴森吸尘器")
    print(f"{'='*60}")


if __name__ == "__main__":
    demo_multi_turn()
    print("\n对话记忆模块完成！接下来可以组装完整的系统。")
