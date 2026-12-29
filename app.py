import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from google import genai

# project functions (exported from src/modules/__init__.py)
from src.modules import (
    load_pdf,
    make_chunks,
    embed_chunks,
    store_chunks,
    retrieve,
    get_collection,
    answer,
    build_prompt,
)

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
client_llm = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


# ---------- PDF processing ----------
def index_pdf(uploaded_file):
    # save to a temp file because load_pdf is given a path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name

    pages = load_pdf(path)
    if hasattr(pages, "to_dict"):  # in case a DataFrame is returned
        pages = pages.to_dict("records")

    chunks = make_chunks(pages)
    vectors = embed_chunks(chunks)

    # clear the previous file before adding the new one
    collection = get_collection()
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    store_chunks(chunks, vectors)
    os.remove(path)
    return len(pages), len(chunks)


# ---------- UI ----------
st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.markdown(
    "<style>.stChatMessage p {unicode-bidi: plaintext;}</style>",
    unsafe_allow_html=True,
)
st.title("Chat with your PDF 📄")

with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded and st.session_state.get("indexed_file") != uploaded.name:
        with st.spinner("Processing the document..."):
            n_pages, n_chunks = index_pdf(uploaded)
        st.session_state.indexed_file = uploaded.name
        st.session_state.messages = []  # start a new chat
        st.success(f"Done: {n_pages} pages, {n_chunks} chunks")

    if st.session_state.get("indexed_file"):
        st.caption(f"Current file: {st.session_state.indexed_file}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}**")
                    st.caption(s["text"])

# new question
if question := st.chat_input("Ask a question about your PDF..."):
    if not st.session_state.get("indexed_file"):
        st.warning("Upload a PDF from the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            reply, sources = answer(question)
        st.markdown(reply)
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"**Page {s['page']}**")
                st.caption(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )