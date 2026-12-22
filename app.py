
import streamlit as st
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.title("LangChain + Groq PDF Chatbot")

# 1. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=2048,
    reasoning_effort="medium"
)

# 2. Initialize free local embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    with open("sample.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # 4. Load document
    loader = PyPDFLoader("sample.pdf")
    documents = loader.load()

    # 5. Split document into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # 6. Create FAISS vector store
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    st.success("PDF processed successfully!")

    # 7. User question
    question = st.text_input("Ask a question")

    if question:

        # 8. Retrieve relevant documents
        docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        # 9. Create prompt
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are a helpful assistant.
                Answer only using the provided context.
                If the answer is unavailable, say you don't know.

                Context:
                {context}"""
            ),
            ("human", "{question}")
        ])

        # 10. Create LangChain chain
        chain = (
            prompt
            | llm
            | StrOutputParser()
        )

        # 11. Generate answer
        with st.spinner("Generating answer..."):

            answer = chain.invoke({
                "context": context,
                "question": question
            })

        st.subheader("Answer")
        st.write(answer)

        # 12. Show retrieved documents
        with st.expander("View source documents"):
            for doc in docs:
                st.write(doc.page_content)
                st.write(doc.metadata)
