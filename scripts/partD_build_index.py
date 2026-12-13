import chromadb
import numpy as np
import pandas as pd
from functools import partial
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.eta_utils import md, write_section
from src.retrieval import COLLECTION, STORE, embed, indexed, load_docs

write_section = partial(write_section, path="reports/partD_support_assistant.md")

docs = load_docs()
texts = [indexed(d) for d in docs]
len_text, len_idx = max(len(d["text"]) for d in docs), max(len(t) for t in texts)
print(f"documents: {len(docs)} | longest policy text: {len_text} chars | longest indexed string: {len_idx} chars")

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
assert all(len(splitter.split_text(d["text"])) == 1 for d in docs)
assert all(len(splitter.split_text(t)) == 1 for t in texts)
print("recursive splitter, chunk size 300: all 18 documents stay single chunks (text alone and indexed string)")

vecs = embed(texts)
assert vecs.shape == (len(docs), 384), vecs.shape
assert np.all(np.abs(np.linalg.norm(vecs.astype(np.float64), axis=1) - 1) < 1e-6)
print("embedding dimension 384 and unit length (within 1e-6): OK")

client = chromadb.PersistentClient(path=STORE)
try:
    client.delete_collection(COLLECTION)
except Exception:
    pass
try:
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
except Exception:
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
col.add(ids=[d["doc_id"] for d in docs], documents=texts, embeddings=vecs.tolist(),
        metadatas=[{"category": d["doc_id"][5:7]} for d in docs])      # two letters after "ZPOL-"
print("collection count:", col.count())
assert col.count() == len(docs)

# prove the space is cosine: 1 - distance must equal the numpy cosine similarity of the best match
q = embed(["I never received a refund for a missing item"])[0]
top = col.query(query_embeddings=[q.tolist()], n_results=1)
best_np = float((vecs @ q).max())
assert abs((1 - top["distances"][0][0]) - best_np) < 1e-3
print("cosine space check OK: 1 - distance =", round(1 - top["distances"][0][0], 4), "numpy =", round(best_np, 4))

# one query restricted by metadata: only refund policies
res = col.query(query_embeddings=[q.tolist()], n_results=3, where={"category": "RF"})
filt = pd.DataFrame({"doc_id": res["ids"][0], "similarity": [1 - d for d in res["distances"][0]]})
print(filt.to_string(index=False))

write_section("index", "# Part D: support assistant\n\n## Retrieval index\n\n"
              f"Each of the {len(docs)} help-centre documents is indexed as the string `<doc_id>: <text>` because customers quote "
              "policy identifiers. Longest document: "
              f"**{len_text} characters** for the policy text alone and **{len_idx} characters** for the indexed string. "
              "A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks in both cases, so one "
              "document is one chunk.\n\n"
              "Embeddings: all-MiniLM-L6-v2 with normalised vectors, same model for documents and queries; asserted dimension 384 and "
              "unit length within 1e-6. Store: persisted ChromaDB collection with cosine distance (similarity = 1 - distance), "
              f"metadata category = the two letters after ZPOL-. **Collection count: {col.count()}.**\n\n"
              "Metadata-filtered query (category RF only), query 'I never received a refund for a missing item':\n\n" + md(filt) + "\n")