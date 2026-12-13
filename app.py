import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from google import genai

# دوالك اللي عملتها (من src/modules/__init__.py)
from src.modules import (
    load_pdf,
    make_chunks,
    embed_chunks,
    store_chunks,
    retrieve,
    collection,
    answer,
    build_prompt,
)

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
client_llm = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


# ---------- معالجة الـ PDF ----------
def index_pdf(uploaded_file):
    # حفظ الملف مؤقتاً لأن load_pdf بتاخد مسار
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name

    pages = load_pdf(path)
    if hasattr(pages, "to_dict"):  # لو رجّعت DataFrame
        pages = pages.to_dict("records")

    chunks = make_chunks(pages)
    vectors = embed_chunks(chunks)

    # امسح القديم قبل ما تضيف الجديد
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    store_chunks(chunks, vectors)
    os.remove(path)
    return len(pages), len(chunks)


# ---------- الواجهة ----------
st.set_page_config(page_title="اسأل ملفك", page_icon="📄")
st.markdown(
    "<style>.stChatMessage p {unicode-bidi: plaintext;}</style>",
    unsafe_allow_html=True,
)
st.title("اسأل ملفك 📄")

with st.sidebar:
    st.header("الملف")
    uploaded = st.file_uploader("ارفع PDF", type="pdf")

    if uploaded and st.session_state.get("indexed_file") != uploaded.name:
        with st.spinner("بجهّز الملف..."):
            n_pages, n_chunks = index_pdf(uploaded)
        st.session_state.indexed_file = uploaded.name
        st.session_state.messages = []  # ابدأ محادثة جديدة
        st.success(f"تم: {n_pages} صفحة، {n_chunks} chunk")

    if st.session_state.get("indexed_file"):
        st.caption(f"الملف الحالي: {st.session_state.indexed_file}")

    if st.button("مسح المحادثة"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# عرض المحادثة السابقة
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("المصادر"):
                for s in msg["sources"]:
                    st.markdown(f"**صفحة {s['page']}**")
                    st.caption(s["text"])

# سؤال جديد
if question := st.chat_input("اكتب سؤالك..."):
    if not st.session_state.get("indexed_file"):
        st.warning("ارفع ملف PDF الأول من الشريط الجانبي.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("بدوّر في الملف..."):
            reply, sources = answer(question)
        st.markdown(reply)
        with st.expander("المصادر"):
            for s in sources:
                st.markdown(f"**صفحة {s['page']}**")
                st.caption(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )