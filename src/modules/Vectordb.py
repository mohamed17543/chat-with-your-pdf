import uuid

import chromadb
import streamlit as st

# store in vector database


@st.cache_resource
def get_client():
    return chromadb.EphemeralClient()


def get_collection():
    """Return a collection that belongs to the current user session only."""
    if "collection_name" not in st.session_state:
        st.session_state.collection_name = f"pdf_{uuid.uuid4().hex}"
    return get_client().get_or_create_collection(st.session_state.collection_name)


def store_chunks(chunks, vectors):
    get_collection().add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
