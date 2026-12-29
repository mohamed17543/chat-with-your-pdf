from src.modules.Vectordb import get_collection
from src.modules.model import embed_question

# retrieve

def retrieve(question, top_k=4):
    q_vector = embed_question(question).tolist()

    results = get_collection().query(
        query_embeddings=[q_vector],
        n_results=top_k,
    )

    found = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        found.append({"page": meta["page"], "text": text})
    return found