# src/rag.py
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools import DuckDuckGoSearchRun
from src.vectorstore import get_retriever

GROQ_MODEL = "llama-3.1-8b-instant"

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


def get_llm():
    return ChatGroq(model=GROQ_MODEL)  # reads GROQ_API_KEY from environment


def get_agent():
    llm = get_llm()
    duck = DuckDuckGoSearchRun()

    doc_prompt = ChatPromptTemplate.from_template("""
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
""")

    web_prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. The document did not contain enough information to answer the question.
Use the web search results below to answer instead.

Web search results:
{web_result}

Previous conversation:
{chat_history}

Question: {question}

Answer:
""")

    def chain(question: str, chat_history: list) -> str:
        retriever = get_retriever()

        # Step 1: search the document
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        print(f"\n--- Retrieved {len(docs)} chunks ---")

        # Step 2: format chat history
        history_text = ""
        for q, a in chat_history:
            history_text += f"Human: {q}\nAssistant: {a}\n\n"

        # Step 3: ask LLM using document context
        runnable = doc_prompt | llm | StrOutputParser()
        answer = runnable.invoke({
            "context": context,
            "question": question,
            "chat_history": history_text,
        })
        print(f"--- First answer: {answer[:150]} ---")

        # Step 4: check if LLM couldn't answer from doc
        # New — only checks first sentence
        first_sentence = answer.split(".")[0].lower()
        needs_web = any(phrase in first_sentence for phrase in FALLBACK_PHRASES)
        print(f"--- Needs web: {needs_web} ---")
        print(f"--- First sentence: {first_sentence} ---")
        if needs_web:
            print("--- LLM couldn't answer from doc, searching web ---")
            web_result = duck.run(question)
            print(f"--- Web result: {web_result[:200]} ---\n")

            web_runnable = web_prompt | llm | StrOutputParser()
            answer = web_runnable.invoke({
                "web_result": web_result,
                "question": question,
                "chat_history": history_text,
            })
        else:
            print("--- Doc had the answer, skipping web ---\n")

        return answer

    return chain


def ask(agent, question: str, chat_history: list) -> str:
    return agent(question, chat_history)