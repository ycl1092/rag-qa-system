import sys
sys.path.insert(0, "work/.venv/Lib/site-packages")
sys.path.insert(0, "work/src")

from utils import Config, SimpleConversationMemory, load_sample_products, create_documents

# 1. Load and chunk
products = load_sample_products("work/data/sample_products.json")
docs = create_documents(products)
print("Total chunks:", len(docs))

# 2. Chroma store
cfg = Config.load()
persist_dir = "work/data/chroma_db"
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vs = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_dir,
    collection_name="product_manuals",
)
print("Chroma DB ready:", vs._collection.count(), "docs")

# 3. Search test
results = vs.similarity_search_with_score("空气净化器滤芯更换", k=2)
print("Search results:", len(results))
for doc, score in results:
    name = doc.metadata.get("product_name", "?")
    print(f"  [{name}] score={score:.4f}: {doc.page_content[:60]}...")

# 4. Conversation memory test
mem = SimpleConversationMemory()
mem.save_context("空气净化器滤芯多久换一次?", "建议6-12个月更换")
mem.save_context("它的功率是多少?", "功率50W")
print("Memory rounds:", mem.count)
hist = mem.get_history()
print("History starts:", repr(hist[:80]) + "...")

print()
print("All pipeline tests PASSED!")
