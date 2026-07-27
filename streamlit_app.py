"""
streamlit_app.py
-----------------
Stage 5 (optional, for demo purposes): a simple chat-style UI on top
of the FastAPI backend, so you can show a live demo in interviews
instead of just a notebook.

Run with:
    streamlit run streamlit_app.py

Make sure the FastAPI server (app.py) is running on localhost:8000.
"""

import requests
import streamlit as st

API_URL = "http://localhost:8000/ask"

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄")
st.title("📄 Document Q&A — RAG Demo")
st.write("Ask a question about the documents that were ingested into the vector store.")

question = st.text_input("Your question:")

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving context and generating answer..."):
        try:
            response = requests.post(API_URL, json={"question": question}, timeout=30)
            response.raise_for_status()
            data = response.json()

            st.subheader("Answer")
            st.write(data["answer"])

            st.subheader("Sources used")
            st.write(", ".join(set(data["sources"])))

            with st.expander("Show retrieved chunks (debug view)"):
                for chunk in data["retrieved_chunks"]:
                    st.markdown(f"**{chunk['source']}** (score: {chunk['score']})")
                    st.caption(chunk["text"])
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the API: {e}")
