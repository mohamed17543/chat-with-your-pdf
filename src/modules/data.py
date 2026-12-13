import pandas as pd
from transformers import pipeline
import io
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter


# read data 

def load_pdf(file_buffer:io.BytesIO) -> pd.DataFrame:
    """ load data from a pdf file buffer and return a text representation of the data
    Args:
        file_buffer (io.BytesIO): pdf file buffer
        
        Returns:
        pd.DataFrame: DataFrame containing the extracted text from each page
    """
    reader = PdfReader(file_buffer)

    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        pages.append({"page": i + 1, "text": text})

    return pages


# chunks 

def make_chunks(pages, chunk_size=500, overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    chunks = []
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            chunks.append({"page": p["page"], "text": piece})

    return chunks