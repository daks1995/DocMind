# app.py

import streamlit as st
from src.loader import load_and_split
from src.vectorstore import add_documents, clear_vectorstore
from src.rag import get_agent, ask

st.set_page_config(page_title="DocMind", page_icon="🤖")
st.title("🤖 DocMind")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []
if "uploader_key" not in st.session_state:
    # This is the trick — changing this key forces the uploader to reset
    st.session_state.uploader_key = 0

with st.sidebar:
    st.header("Upload files")
    st.write("Supported: PDF, CSV, TXT, DOCX")

    uploaded_file = st.file_uploader(
        label="Choose a file",
        type=["pdf", "csv", "txt", "docx"],
        key=f"uploader_{st.session_state.uploader_key}",  # dynamic key
    )

    if uploaded_file is not None:
        if uploaded_file.name not in st.session_state.loaded_files:
            with st.spinner(f"Loading '{uploaded_file.name}'..."):
                temp_path = f"data/{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                chunks = load_and_split(temp_path)
                add_documents(chunks)

                st.session_state.loaded_files.append(uploaded_file.name)
                st.session_state.agent = get_agent()
                # Fix 1 — clear chat when new file is loaded
                st.session_state.chat_history = []

            st.success(f"'{uploaded_file.name}' loaded!")
        else:
            st.info(f"'{uploaded_file.name}' is already loaded.")

    if st.session_state.loaded_files:
        st.markdown("**Loaded files:**")
        for name in st.session_state.loaded_files:
            st.markdown(f"- {name}")

        if st.button("🗑️ Clear all files"):
            clear_vectorstore()
            st.session_state.loaded_files = []
            st.session_state.agent = None
            st.session_state.chat_history = []
            # Fix 2 — increment key to force uploader to reset
            st.session_state.uploader_key += 1
            st.rerun()

# Chat area
for question, answer in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer)

if question := st.chat_input("Ask a question about your files..."):
    if st.session_state.agent is None:
        st.warning("Please upload a file first.")
    else:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask(st.session_state.agent, question, st.session_state.chat_history)
            st.write(answer)

        st.session_state.chat_history.append((question, answer))