
# -----------------------------------------------------------------------------
# PROBLEM 1: LangChain import paths broken
# -----------------------------------------------------------------------------
"""
PROBLEM: ModuleNotFoundError for langchain imports
SYMPTOM:
    ModuleNotFoundError: No module named 'langchain.text_splitter'
    ModuleNotFoundError: No module named 'langchain.document_loaders'

ROOT CAUSE: LangChain restructured their packages in newer versions.
            They moved submodules into separate installable packages.
            Course videos were recorded with older LangChain versions
            so imports shown in tutorials no longer work.

SOLUTION: Update imports to use new package structure.

REFERENCE TABLE - Old vs New imports:
    OLD: from langchain.text_splitter import RecursiveCharacterTextSplitter
    NEW: from langchain_text_splitters import RecursiveCharacterTextSplitter

    OLD: from langchain.document_loaders import TextLoader
    NEW: from langchain_community.document_loaders import TextLoader

    OLD: from langchain.embeddings import HuggingFaceEmbeddings
    NEW: from langchain_huggingface import HuggingFaceEmbeddings

    OLD: from langchain.vectorstores import Chroma
    NEW: from langchain_community.vectorstores import Chroma

    OLD: from langchain.llms import Ollama
    NEW: from langchain_ollama import OllamaLLM

    OLD: from langchain.vectorstores import FAISS
    NEW: from langchain_community.vectorstores import FAISS

GENERAL RULE:
    If you see ModuleNotFoundError with langchain:
    1. Check if module moved to langchain_community
    2. Check if module moved to its own package (langchain_text_splitters,
       langchain_huggingface, langchain_ollama etc.)
    3. Install missing package with: uv add package-name

PACKAGES TO INSTALL:
    uv add langchain
    uv add langchain-community
    uv add langchain-text-splitters
    uv add langchain-huggingface
    uv add langchain-ollama
    uv add langgraph

LESSON LEARNED:
    - AI/ML libraries update very fast — tutorials go outdated quickly
    - Always check the official docs for current import paths
    - ModuleNotFoundError with langchain = import path has changed
"""

# BEFORE (broken)
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.document_loaders import TextLoader
# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import Chroma
# from langchain.llms import Ollama

# AFTER (working — 2026 imports)
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import TextLoader
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_ollama import ChatOllama


# -----------------------------------------------------------------------------
# PROBLEM 2: create_react_agent not found in langchain.agents
# -----------------------------------------------------------------------------
"""
PROBLEM: ImportError: cannot import name 'create_react_agent' from 'langchain.agents'

SYMPTOM:
    ImportError: cannot import name 'create_react_agent' from 'langchain.agents'

ROOT CAUSE: In newer versions of LangChain, create_react_agent moved out of
            langchain.agents and into the separate langgraph package.
            LangGraph is now the recommended way to build agents.

SOLUTION: Install langgraph and import from there instead.

    OLD: from langchain.agents import create_react_agent
    NEW: from langgraph.prebuilt import create_react_agent

INSTALL:
    uv add langgraph

LESSON LEARNED:
    - LangChain is moving agent logic into LangGraph
    - If agent-related imports break, check langgraph first
"""

# BEFORE (broken)
# from langchain.agents import create_react_agent

# AFTER (working)
# from langgraph.prebuilt import create_react_agent


# -----------------------------------------------------------------------------
# PROBLEM 3: AgentExecutor not found in langchain.agents
# -----------------------------------------------------------------------------
"""
PROBLEM: ImportError: cannot import name 'AgentExecutor' from 'langchain.agents'

SYMPTOM:
    ImportError: cannot import name 'AgentExecutor' from 'langchain.agents'

ROOT CAUSE: AgentExecutor has been deprecated and removed in newer LangChain
            versions. LangGraph's create_react_agent now handles everything
            that AgentExecutor used to do — no need for it anymore.

SOLUTION: Remove AgentExecutor entirely. Use create_react_agent from LangGraph
          which returns an agent you can call directly with .invoke()

    OLD:
        agent = create_react_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        response = executor.invoke({"input": question})

    NEW:
        agent = create_react_agent(llm, tools)
        response = agent.invoke({"messages": [("human", question)]})

LESSON LEARNED:
    - AgentExecutor is legacy — LangGraph replaces it entirely
    - LangGraph agents use "messages" format instead of "input"
    - The response["messages"][-1].content gives the final answer
"""

# BEFORE (broken)
# from langchain.agents import AgentExecutor
# executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
# response = executor.invoke({"input": question})
# answer = response["output"]

# AFTER (working)
# from langgraph.prebuilt import create_react_agent
# agent = create_react_agent(llm, tools)
# response = agent.invoke({"messages": [("human", question)]})
# answer = response["messages"][-1].content


# -----------------------------------------------------------------------------
# PROBLEM 4: OllamaLLM does not support tools (bind_tools error)
# -----------------------------------------------------------------------------
"""
PROBLEM: AttributeError: 'OllamaLLM' object has no attribute 'bind_tools'

SYMPTOM:
    AttributeError: 'OllamaLLM' object has no attribute 'bind_tools'
    Raised inside langgraph when trying to create_react_agent

ROOT CAUSE: OllamaLLM is a text-completion class — it only generates text.
            Tool use requires a Chat model that supports the message format
            needed for tool calling. ChatOllama supports this, OllamaLLM does not.

SOLUTION: Switch from OllamaLLM to ChatOllama.

    OLD: from langchain_ollama import OllamaLLM
         llm = OllamaLLM(model="llama3.2")

    NEW: from langchain_ollama import ChatOllama
         llm = ChatOllama(model="llama3.2")

LESSON LEARNED:
    - Always use Chat models (ChatOllama, ChatOpenAI) when building agents
    - Text-completion models (OllamaLLM) cannot use tools
    - Rule of thumb: agents = Chat models, simple chains = either
"""

# BEFORE (broken)
# from langchain_ollama import OllamaLLM
# llm = OllamaLLM(model="llama3.2")

# AFTER (working)
# from langchain_ollama import ChatOllama
# llm = ChatOllama(model="llama3.2")


# -----------------------------------------------------------------------------
# PROBLEM 5: Local LLM (llama3.2) not using tools reliably
# -----------------------------------------------------------------------------
"""
PROBLEM: Agent answers from its own knowledge instead of searching the document

SYMPTOM:
    - Agent ignores the search_document tool
    - Answers general knowledge questions instead of searching the file
    - Even with a system prompt telling it to always search, it doesn't

ROOT CAUSE: Small local models like llama3.2 are not well trained for
            tool/function calling. They often ignore tools and just answer
            from their training data. This is a model capability limitation,
            not a code bug.

SOLUTION: Switch to forced retrieval instead of agentic tool selection.
          Always retrieve relevant chunks first, then pass them to the LLM.
          This guarantees the document is always searched.

    AGENTIC (unreliable with small models):
        agent decides when to call search_document tool

    FORCED RETRIEVAL (reliable with any model):
        always retrieve → always pass context → LLM answers from context

CODE PATTERN:
    docs = retriever.invoke(question)
    context = "\\n\\n".join([doc.page_content for doc in docs])
    answer = llm.invoke(prompt.format(context=context, question=question))

LESSON LEARNED:
    - True agentic tool use works best with large cloud models (Claude, GPT-4)
    - Local models are great for answering but not for deciding when to search
    - Forced retrieval is more reliable and predictable for document Q&A
    - You can always upgrade to a smarter model later without changing the app
"""

# WORKING PATTERN — forced retrieval
# def chain(question: str, chat_history: list):
#     docs = retriever.invoke(question)
#     context = "\n\n".join([doc.page_content for doc in docs])
#     answer = runnable.invoke({
#         "context": context,
#         "question": question,
#         "chat_history": history_text,
#     })
#     return answer


# -----------------------------------------------------------------------------
# PROBLEM 6: create_retriever_tool import path broken
# -----------------------------------------------------------------------------
"""
PROBLEM: ModuleNotFoundError: No module named 'langchain.tools.retriever'

SYMPTOM:
    ModuleNotFoundError: No module named 'langchain.tools.retriever'

ROOT CAUSE: create_retriever_tool moved from langchain.tools to langchain_core.

SOLUTION:
    OLD: from langchain.tools.retriever import create_retriever_tool
    NEW: from langchain_core.tools.retriever import create_retriever_tool

LESSON LEARNED:
    - Core utilities are moving into langchain_core
    - langchain_core is the stable base package — prefer imports from there
"""

# BEFORE (broken)
# from langchain.tools.retriever import create_retriever_tool

# AFTER (working)
# from langchain_core.tools.retriever import create_retriever_tool


# -----------------------------------------------------------------------------
# PROBLEM 7: LLM only answers from document, ignores its own knowledge
# -----------------------------------------------------------------------------
"""
PROBLEM: App says "I could not find that in the document" even for questions
         it could reasonably answer using its own general knowledge.

SYMPTOM:
    User asks: "Where does she live?" → App answers: "Austin"
    User asks: "Is that a good city for tech jobs?" → App answers:
    "I could not find that in the document."
    (Even though the LLM knows about Austin — it was told not to use own knowledge)

ROOT CAUSE: The original prompt was too strict — it told the LLM to ONLY use
            the document and never use its own knowledge. This is fine for
            strict document Q&A but bad for follow-up questions that go beyond
            the document (e.g. general knowledge questions, context from chat history).

SOLUTION: Update the prompt to give the LLM three options:
    1. Answer from the document context if the answer is there
    2. Answer from conversation history if it can infer from prior turns
    3. Answer from its own knowledge if neither helps, but label it clearly

BEFORE (strict — document only):
    prompt = ChatPromptTemplate.from_template(\"\"\"
    You are a helpful assistant. Use ONLY the context below to answer the question.
    If the answer is not in the context, say "I could not find that in the document."
    Do not use your own knowledge.

    Context:
    {context}

    Previous conversation:
    {chat_history}

    Question: {question}

    Answer:
    \"\"\")

AFTER (smart — document + history + own knowledge):
    prompt = ChatPromptTemplate.from_template(\"\"\"
    You are a helpful assistant. Use the context and conversation history below to answer the question.

    Rules:
    - If the answer is in the context, use it.
    - If the answer is not in the context but you can infer it from the conversation history, use that.
    - If neither the context nor history helps, answer from your own knowledge but say "Based on my own knowledge:"
    - Never make up facts about the person in the document.

    Context:
    {context}

    Previous conversation:
    {chat_history}

    Question: {question}

    Answer:
    \"\"\")

WHY THIS WORKS:
    - The LLM now has a clear decision tree to follow
    - It still prioritises the document first
    - It uses memory (chat history) second
    - It falls back to general knowledge last, but labels it honestly
    - The rule "never make up facts about the person" prevents hallucination

LESSON LEARNED:
    - Prompt design is as important as code design
    - Being too strict ("ONLY use the document") breaks natural conversation
    - Give the LLM clear rules and a fallback — don't just restrict it
    - Labelling own knowledge ("Based on my own knowledge:") keeps the app honest
"""

# BEFORE (too strict)
# prompt = ChatPromptTemplate.from_template("""
# You are a helpful assistant. Use ONLY the context below to answer the question.
# If the answer is not in the context, say "I could not find that in the document."
# Do not use your own knowledge.
# Context: {context}
# Previous conversation: {chat_history}
# Question: {question}
# Answer:
# """)

# AFTER (smart and honest)
# prompt = ChatPromptTemplate.from_template("""
# You are a helpful assistant. Use the context and conversation history below to answer the question.
# Rules:
# - If the answer is in the context, use it.
# - If the answer is not in the context but you can infer it from the conversation history, use that.
# - If neither the context nor history helps, answer from your own knowledge but say "Based on my own knowledge:"
# - Never make up facts about the person in the document.
# Context: {context}
# Previous conversation: {chat_history}
# Question: {question}
# Answer:
# """)


# =============================================================================
# QUICK REFERENCE — Most common working imports for this stack (2026)
# =============================================================================
"""
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools.retriever import create_retriever_tool
from langgraph.prebuilt import create_react_agent
"""
