from sentence_transformers import SentenceTransformer
import streamlit as st

# encodding 


@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = get_model()


def embed_chunks(chunks):
    texts = [c["text"] for c in chunks]
    return model.encode(texts, show_progress_bar=True)