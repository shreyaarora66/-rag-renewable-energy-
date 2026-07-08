import streamlit as st
from src.retrieval import retrieve
from src.generation import generate_answer

st.title("RAG over Renewable Energy Docs")

query = st.text_input("Ask a question about solar, wind, hydro, geothermal, or storage:")

if query:
    with st.spinner("Retrieving and generating..."):
        chunks = retrieve(query, k=4)
        answer = generate_answer(query, chunks)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    for i, c in enumerate(chunks):
        with st.expander(f"[{i+1}] {c['source']} (score: {c['score']:.3f})"):
            st.write(c["text"])
