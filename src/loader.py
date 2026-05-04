# src/loader.py

import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    CSVLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_file(file_path: str):
    """
    Look at the file extension and pick the right loader.
    Returns a list of LangChain Document objects.
    """
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)
    elif extension == ".csv":
        loader = CSVLoader(file_path)
    elif extension == ".txt":
        loader = TextLoader(file_path)
    elif extension == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {extension}")

    return loader.load()


def split_documents(documents):
    """
    Break documents into smaller chunks so the LLM can process them.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,   # was 300
        chunk_overlap=40, # was 50
    )
    return splitter.split_documents(documents)


def load_and_split(file_path: str):
    """
    Convenience function: load a file AND split it in one call.
    This is what the rest of the app will use.
    """
    documents = load_file(file_path)
    chunks = split_documents(documents)

    print(f"Loaded '{file_path}' → {len(documents)} pages → {len(chunks)} chunks")

    return chunks