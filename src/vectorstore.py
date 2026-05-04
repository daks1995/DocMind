# src/vectorstore.py

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_vectorstore = None


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def add_documents(chunks):
    global _vectorstore
    embeddings = get_embeddings()
    _vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"FAISS index built with {len(chunks)} chunks")


def clear_vectorstore():
    global _vectorstore
    _vectorstore = None
    print("FAISS vectorstore cleared")


def get_retriever():
    if _vectorstore is None:
        raise ValueError("No documents loaded yet. Please upload a file first.")
    return _vectorstore.as_retriever(search_kwargs={"k": 10})