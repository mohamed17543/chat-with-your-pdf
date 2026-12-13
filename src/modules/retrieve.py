from src.modules.Vectordb import collection
from src.modules import model

# retrieve

def retrieve(question, top_k=1):
    q_vector = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[q_vector],
        n_results=top_k,
    )

    found = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        found.append({"page": meta["page"], "text": text})
    return found