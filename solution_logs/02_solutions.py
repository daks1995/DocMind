# -----------------------------------------------------------------------------
# SESSION 02 — Agentic RAG: Web Search, Multi-File, Deployment
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# PROBLEM 1: AgentExecutor removed from langchain.agents
# -----------------------------------------------------------------------------
"""
PROBLEM: ImportError: cannot import name 'AgentExecutor' from 'langchain.agents'

SYMPTOM:
    ImportError: cannot import name 'AgentExecutor' from 'langchain.agents'
    Raised when trying to build a ReAct agent with tool calling.

ROOT CAUSE: AgentExecutor was deprecated and removed in newer LangChain versions.
            LangGraph's create_react_agent now handles everything AgentExecutor
            used to do. Tutorials using AgentExecutor are outdated.

SOLUTION: Drop AgentExecutor entirely. Instead of a true ReAct agent, use
          a simpler and more reliable pattern — forced retrieval with a
          Python if/else deciding when to call web search.

    BROKEN (AgentExecutor approach):
        from langchain.agents import AgentExecutor, create_react_agent
        agent = create_react_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        response = executor.invoke({"input": question})

    WORKING (forced retrieval + conditional web search):
        docs = retriever.invoke(question)
        context = "\\n\\n".join([doc.page_content for doc in docs])
        answer = (doc_prompt | llm | StrOutputParser()).invoke({...})
        if any(phrase in answer.lower() for phrase in FALLBACK_PHRASES):
            web_result = duck.run(question)
            answer = (web_prompt | llm | StrOutputParser()).invoke({...})

LESSON LEARNED:
    - AgentExecutor is legacy — do not use it in new projects
    - Small local models (llama3.2) are unreliable at tool selection anyway
    - Forced retrieval is simpler, more predictable, and works with any model
    - Save true agentic tool calling for LangGraph with a capable cloud model
"""


# -----------------------------------------------------------------------------
# PROBLEM 2: DuckDuckGo missing underlying package
# -----------------------------------------------------------------------------
"""
PROBLEM: ImportError: Could not import ddgs python package

SYMPTOM:
    ImportError: Could not import ddgs python package.
    Please install it with pip install -U ddgs
    Raised when initialising DuckDuckGoSearchRun()

ROOT CAUSE: DuckDuckGoSearchRun in langchain-community depends on the ddgs
            package internally. Installing duckduckgo-search alone is not
            enough — ddgs is a separate package that also needs to be installed.

SOLUTION: Install ddgs explicitly:
    uv add ddgs

LESSON LEARNED:
    - LangChain community wrappers often have hidden dependencies
    - If you see "Could not import X", install that exact package name
    - Always read the full error message — it tells you exactly what to install
"""


# -----------------------------------------------------------------------------
# PROBLEM 3: Groq model decommissioned
# -----------------------------------------------------------------------------
"""
PROBLEM: groq.BadRequestError: The model llama3-8b-8192 has been decommissioned

SYMPTOM:
    groq.BadRequestError: Error code: 400
    The model llama3-8b-8192 has been decommissioned and is no longer supported.

ROOT CAUSE: Groq regularly deprecates older model versions. llama3-8b-8192
            was removed and replaced with newer versions.

SOLUTION: Update the model name in rag.py:
    OLD: GROQ_MODEL = "llama3-8b-8192"
    NEW: GROQ_MODEL = "llama-3.1-8b-instant"

    Always check https://console.groq.com/docs/models for current model names.

LESSON LEARNED:
    - Cloud model names change frequently — don't hardcode them without checking
    - Keep model names in a single constant at the top of the file
      so they're easy to update in one place
    - Bookmark the provider's model list page for quick reference
"""


# -----------------------------------------------------------------------------
# PROBLEM 4: Groq API key not found despite .env file existing
# -----------------------------------------------------------------------------
"""
PROBLEM: groq.GroqError: The api_key client option must be set

SYMPTOM:
    groq.GroqError: The api_key client option must be set either by passing
    api_key to the client or by setting the GROQ_API_KEY environment variable

ROOT CAUSE: The .env file existed but load_dotenv() was either missing or
            placed after the import that needed the key. The environment
            variable was never loaded before ChatGroq() tried to read it.

SOLUTION: Add load_dotenv() at the very top of rag.py, before all other imports:

    from dotenv import load_dotenv
    load_dotenv()   # must be first — loads .env into environment

    from langchain_groq import ChatGroq
    ...

    Also make sure .env is in the project root (same folder as app.py),
    not inside src/.

LESSON LEARNED:
    - load_dotenv() must run before anything tries to read environment variables
    - .env must be in the project root, not in a subfolder
    - Never export API keys in the terminal — they disappear when session closes
    - Always use .env for local secrets and add .env to .gitignore immediately
"""


# -----------------------------------------------------------------------------
# PROBLEM 5: Retriever created too early — before file is uploaded
# -----------------------------------------------------------------------------
"""
PROBLEM: App answers from wrong document or says no content found

SYMPTOM:
    LLM answers about a completely different topic (e.g. "Amoris Laetitia"
    when a lease was uploaded). Retrieved chunks are from the wrong file.

ROOT CAUSE: get_retriever() was called once inside get_agent() at startup,
            before any file was uploaded. The retriever was frozen pointing
            at an empty or stale vectorstore. Even after a new file was
            uploaded, the retriever never updated.

SOLUTION: Move get_retriever() inside chain() so it's called fresh on
          every question, always picking up the current vectorstore state:

    BROKEN — retriever created once at startup:
        def get_agent():
            retriever = get_retriever()   # called once, frozen here
            def chain(question, chat_history):
                docs = retriever.invoke(question)   # always uses old retriever

    WORKING — retriever created fresh on every question:
        def get_agent():
            def chain(question, chat_history):
                retriever = get_retriever()   # fresh every time
                docs = retriever.invoke(question)

LESSON LEARNED:
    - Be careful about WHEN objects are created vs WHEN they are used
    - A retriever is just a pointer to the vectorstore at creation time
    - If the vectorstore changes after the retriever is created, the
      retriever won't see the new data
    - When in doubt, create retriever fresh — the performance cost is minimal
"""


# -----------------------------------------------------------------------------
# PROBLEM 6: Web search firing even when document has the answer
# -----------------------------------------------------------------------------
"""
PROBLEM: App searches the web even when the document contains the answer

SYMPTOM:
    Question: "Where is Leander?" (answer is in the lease as Leander, TX)
    App searches the web anyway and returns irrelevant results.

ROOT CAUSE 1 (first attempt): The fallback detection checked the entire
    answer string. The LLM correctly answered from the document but added
    a phrase like "the document doesn't provide more details" at the end,
    which matched a FALLBACK_PHRASE and incorrectly triggered web search.

ROOT CAUSE 2 (web search decision logic): An earlier approach tried to
    detect general questions using keyword matching — checking if question
    words appeared in the context. This logic was too aggressive and almost
    always triggered web search.

SOLUTION: Two fixes applied:

    FIX 1 — Check only the first sentence, not the whole answer:
        first_sentence = answer.split(".")[0].lower()
        needs_web = any(phrase in first_sentence for phrase in FALLBACK_PHRASES)

    FIX 2 — Simplest reliable rule: only search web if document returns
    nothing (context under 100 chars). Document always takes priority.

FALLBACK_PHRASES used to detect LLM uncertainty:
    FALLBACK_PHRASES = [
        "based on my own knowledge",
        "i don't know",
        "i cannot find",
        "not mentioned",
        "no information",
        "doesn't provide",
        "does not provide",
        "not in the context",
        "not in the document",
    ]

LESSON LEARNED:
    - Phrase matching on LLM output is fragile — LLMs are verbose
    - Check the smallest meaningful unit (first sentence) not the whole answer
    - Add print statements to see exactly what's triggering fallback logic
    - Document always takes priority — web search is a last resort
"""


# -----------------------------------------------------------------------------
# PROBLEM 7: FAISS not retrieving the right chunks
# -----------------------------------------------------------------------------
"""
PROBLEM: Document has the answer but LLM says it couldn't find it

SYMPTOM:
    Lease contains "Leander, TX 78641" but LLM says:
    "The file does not specifically mention information about the city."
    Terminal shows 6 chunks retrieved but none contain the address.

ROOT CAUSE: Chunk size was too large (300 chars) so "Leander, TX" was buried
            inside a large chunk about something else. FAISS similarity search
            ranked that chunk low because the overall chunk wasn't about location.
            Also k=6 wasn't enough to guarantee the right chunk was included.

SOLUTION: Two tuning changes in loader.py and vectorstore.py:

    1. Reduce chunk size so each chunk is more focused:
        chunk_size=200    # was 300
        chunk_overlap=40  # was 50

    2. Increase k to retrieve more candidates:
        search_kwargs={"k": 10}   # was 6

    IMPORTANT: After changing chunk size, re-upload the document.
               Old chunks (wrong size) stay in memory until you reload.

LESSON LEARNED:
    - RAG quality depends heavily on chunk size and k — tune these together
    - Smaller chunks = more focused = better semantic matching
    - Larger k = more candidates = less likely to miss the right chunk
    - Always re-upload files after changing chunking parameters
    - When the LLM gives wrong answers, check the terminal to see
      what chunks were actually retrieved — that reveals the real problem
"""


# -----------------------------------------------------------------------------
# PROBLEM 8: Chat history persists when new file uploaded
# -----------------------------------------------------------------------------
"""
PROBLEM: Old conversation shows in chat when a new file is loaded

SYMPTOM:
    Upload file A, ask questions, get answers.
    Upload file B — old Q&A from file A still visible in chat.

ROOT CAUSE: st.session_state.chat_history was only cleared when
            "Clear all files" was clicked, not when a new file was uploaded.

SOLUTION: Clear chat_history whenever a new file is successfully loaded:

    if uploaded_file.name not in st.session_state.loaded_files:
        # ... load file, build chunks, add to vectorstore ...
        st.session_state.chat_history = []   # add this line

LESSON LEARNED:
    - Always think about state resets when the data source changes
    - In Streamlit, session_state persists across reruns — clear it explicitly
"""


# -----------------------------------------------------------------------------
# PROBLEM 9: File uploader still shows old file after "Clear all files"
# -----------------------------------------------------------------------------
"""
PROBLEM: After clicking "Clear all files", the uploader still shows the
         previously uploaded filename as if it's still loaded.

SYMPTOM:
    Click "Clear all files" → sidebar clears → but file uploader widget
    still shows "resume.pdf" as uploaded.

ROOT CAUSE: Streamlit's st.file_uploader widget holds its own internal state.
            Clearing session_state variables doesn't reset the widget itself.
            The widget only resets if it's re-rendered with a different key.

SOLUTION: Use a dynamic key on the uploader that changes when files are cleared.
          Streamlit treats a widget with a new key as a brand new widget.

    # Add to session state
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    # Use dynamic key on uploader
    uploaded_file = st.file_uploader(
        label="Choose a file",
        type=["pdf", "csv", "txt", "docx"],
        key=f"uploader_{st.session_state.uploader_key}",
    )

    # Increment key when clearing — forces uploader to reset
    if st.button("Clear all files"):
        clear_vectorstore()
        st.session_state.loaded_files = []
        st.session_state.agent = None
        st.session_state.chat_history = []
        st.session_state.uploader_key += 1   # this resets the widget
        st.rerun()

LESSON LEARNED:
    - Streamlit widgets have their own internal state separate from session_state
    - The only way to reset a widget is to change its key
    - This pattern (incrementing key) works for any Streamlit widget you need to reset
"""


# =============================================================================
# QUICK REFERENCE — Agentic RAG final working stack (2026)
# =============================================================================
"""
PACKAGES:
    uv add langchain langchain-community langchain-huggingface
    uv add langchain-groq langchain-core langchain-text-splitters
    uv add faiss-cpu sentence-transformers
    uv add streamlit pypdf docx2txt
    uv add duckduckgo-search ddgs
    uv add python-dotenv

KEY IMPORTS:
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader, Docx2txtLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_community.tools import DuckDuckGoSearchRun

WORKING MODEL (Groq):
    GROQ_MODEL = "llama-3.1-8b-instant"
    llm = ChatGroq(model=GROQ_MODEL)   # reads GROQ_API_KEY from .env

CHUNKING SETTINGS THAT WORKED:
    chunk_size=200
    chunk_overlap=40
    k=10   # chunks to retrieve

ARCHITECTURE PATTERN THAT WORKED:
    1. Always retrieve from document first (forced retrieval, not agentic)
    2. Pass chunks to LLM with doc_prompt
    3. Check first sentence of answer for fallback phrases
    4. If LLM couldn't answer → web search → pass results to LLM with web_prompt
    5. Return final answer as plain string
"""
