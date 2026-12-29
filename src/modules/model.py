from sentence_transformers import SentenceTransformer
import streamlit as st

# encodding 


@st.cache_resource
def get_model():
    return SentenceTransformer("intfloat/multilingual-e5-base")

model = get_model()


def embed_chunks(chunks):
    # E5 models expect "passage: " before documents and "query: " before questions
    texts = ["passage: " + c["text"] for c in chunks]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=True)


def embed_question(question):
    return model.encode("query: " + question, normalize_embeddings=True)