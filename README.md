# DocMind 🤖
### An Agentic RAG Chatbot with Web Search Fallback

DocMind lets you upload a document and have a natural conversation with it. Ask questions about your file — the app retrieves the most relevant sections, passes them to an LLM, and gives you a grounded answer. When the document does not have the answer, it automatically falls back to a live web search.

Built as a hands-on learning project while returning to work after a career break — covers the full RAG pipeline from document loading to cloud deployment.

---

## Live Demo

https://docmind-2vwdrrsggcujhoyoyvsqqu.streamlit.app/

---

## What It Does

- **Upload a document** — PDF, CSV, TXT, or DOCX
- **Ask questions** — the app searches your document semantically, not just by keyword
- **Get grounded answers** — the LLM answers from your document first, not from guesswork
- **Web search fallback** — if the document does not have the answer, the app searches the internet automatically
- **Chat memory** — conversation history is passed into every prompt so the LLM remembers context across turns
- **Multiple files** — upload more than one file and query across all of them at once

---

## How It Works

### 1. Document Loading and Chunking

When you upload a file, it is loaded using the appropriate LangChain loader (PyPDFLoader, CSVLoader, TextLoader, or Docx2txtLoader). The document is then split into small overlapping chunks using RecursiveCharacterTextSplitter:

- chunk_size: 200 characters
- chunk_overlap: 40 characters

Smaller chunks mean each piece of text is more focused, which leads to more accurate semantic search results.

### 2. Embeddings and Vector Store

Each chunk is converted into a vector using the `sentence-transformers/all-MiniLM-L6-v2` embedding model from HuggingFace. These vectors are stored in a FAISS index in memory — a fast similarity search library from Meta.

When you ask a question, the question is also converted to a vector and FAISS finds the 10 most semantically similar chunks from your document.

### 3. RAG Pipeline Built with LCEL

The retrieval and answer generation pipeline is built using **LangChain Expression Language (LCEL)** — the modern, composable way to chain LangChain components together using the `|` pipe operator:

```python
runnable = prompt | llm | StrOutputParser()
answer = runnable.invoke({
    "context": context,
    "question": question,
    "chat_history": history_text,
})
```

Each `|` connects one step to the next:

- `prompt` formats the question, retrieved context, and chat history into a full prompt
- `llm` sends the prompt to the LLM (Groq / Llama 3.1) and gets a response
- `StrOutputParser` extracts the plain text string from the response object

This is the modern LangChain pattern, replacing the older verbose LLMChain approach. The app uses two separate LCEL chains — one for answering from the document and one for answering from web search results.

### 4. Smart Web Search Fallback

The app uses a two-stage approach:

```
Stage 1: Always retrieve from document → LLM tries to answer from document context

Stage 2: Check first sentence of answer for uncertainty phrases
         → if found: search DuckDuckGo → LLM answers again from web results
         → if not found: return document answer directly
```

Uncertainty phrases that trigger web search:
- "based on my own knowledge"
- "i don't know"
- "i cannot find"
- "not mentioned"
- "no information"
- "not in the context"
- "not in the document"

### 5. Chat Memory

The full conversation history is formatted as plain text and injected into every prompt so the LLM can reference earlier turns:

```
Human: What is the monthly rent?
Assistant: The monthly rent is $1,850.
Human: When is it due?
Assistant: ...
```

---

## Limitations

### Web Search (DuckDuckGo)

The app uses DuckDuckGo via `langchain-community`. This works well as a fallback but has some known limitations:

- **Short snippets only** — DuckDuckGo returns brief text snippets, not full web pages. For questions requiring detailed research (e.g. "list all famous actors from Glasgow"), results may only mention one or two names even if many exist
- **No API key required** — great for getting started, but less reliable than paid search APIs
- **Rate limiting** — excessive searches in a short period may be throttled
- **Best for factual lookups** — works well for current facts, news, and definitions but not suited for deep research

For production use or richer results, replacing DuckDuckGo with the **Tavily API** is recommended. Tavily is purpose-built for LLM applications and returns much cleaner, more complete results.

### Local vs Cloud LLM

This app was developed locally using Ollama (llama3.2) and deployed using Groq (llama-3.1-8b-instant). Small models are great for document Q&A but less reliable for complex reasoning or tool selection — which is why forced retrieval is used instead of letting the LLM decide when to search.

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM (local dev) | Ollama — llama3.2 |
| LLM (cloud) | Groq — llama-3.1-8b-instant |
| Embeddings | HuggingFace — all-MiniLM-L6-v2 |
| Vector store | FAISS (in-memory) |
| RAG framework | LangChain + LCEL |
| Web search | DuckDuckGo (langchain-community) |
| Package manager | uv |
| Deployment | Streamlit Cloud |

---

## Project Structure

```
docmind/
├── src/
│   ├── loader.py        # loads PDF, CSV, TXT, DOCX and splits into chunks
│   ├── vectorstore.py   # FAISS vector store (in memory)
│   └── rag.py           # forced retrieval + web fallback + LCEL chains
├── data/                # uploaded files saved here temporarily
├── app.py               # Streamlit UI
├── requirements.txt     # dependencies for Streamlit Cloud
└── README.md
```

---

## Running Locally

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/docmind.git
cd docmind
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your Groq API key**

Create a `.env` file in the project root:
```
GROQ_API_KEY=your-key-here
```

Get a free key at https://console.groq.com

**4. Run the app**
```bash
streamlit run app.py
```

---

## What I Learned

- How RAG pipelines work end to end — chunking, embeddings, vector search, prompt construction
- How to use LCEL to build composable LangChain pipelines with the `|` operator
- How chunk size and retrieval count (k) directly affect answer quality
- The difference between forced retrieval and true agentic tool calling
- Why small local models are unreliable for tool selection but great for answering
- How to manage Streamlit session state across file uploads and chat history
- How to deploy a Streamlit app to the cloud with secret management