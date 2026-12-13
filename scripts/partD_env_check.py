import psutil

print(f"free RAM: {psutil.virtual_memory().available / 1e9:.1f} GB")
try:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("embedding model OK, dimension:", m.get_sentence_embedding_dimension())
except Exception as e:
    print("embedding model FAILED:", type(e).__name__, str(e)[:200])
try:
    from sentence_transformers import CrossEncoder
    CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("cross-encoder OK")
except Exception as e:
    print("cross-encoder FAILED:", type(e).__name__, str(e)[:200])