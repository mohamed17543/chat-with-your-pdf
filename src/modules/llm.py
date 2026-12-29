import os
import streamlit as st

from dotenv import load_dotenv
from google import genai
from src.modules import retrieve



load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@st.cache_resource
def get_llm_client():
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


client_llm = get_llm_client()

# prompt 

def build_prompt(question, top_chunks):
    context = ""
    for c in top_chunks:
        context += f"[page {c['page']}]\n{c['text']}\n\n"

    return f"""Answer the question based on this text only.
If the answer isn't in the text, say that you can't find the answer in the document.
Mention the page number where you found the answer.
Always reply in the same language as the question, even if the text is in another language or the answer isn't found.
Text:
{context}
question: {question}"""



load_dotenv()
client_llm = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def answer(question, top_k=4):
    top_chunks = retrieve(question, top_k)
    prompt = build_prompt(question, top_chunks)

    response = client_llm.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return  response.text, top_chunks  