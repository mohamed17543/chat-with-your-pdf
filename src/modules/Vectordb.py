import chromadb
import streamlit as st

# store in vector database


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection("bdf_collection")

collection = get_collection()


def store_chunks(chunks, vectors):
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )