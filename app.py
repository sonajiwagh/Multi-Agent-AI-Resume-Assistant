
import asyncio
import os
import tempfile

import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agents.supervisor import build_multi_agent_graph
from agents.mcp_client import invoke_with_mcp


# =====================================
# 1. CONFIGURATION
# =====================================

load_dotenv(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".env"
    )
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:

    st.error("Groq API key not found in .env file!")

    st.stop()


st.set_page_config(
    page_title="Multi-Agent Resume Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Agent AI Resume Assistant")

st.caption(
    "Powered by LangChain, LangGraph, Groq, HuggingFace and FAISS"
)

if os.getenv("MCP_SERVERS_JSON"):

    st.caption("Configured MCP tools are available to the specialist agents.")


# =====================================
# 2. INITIALIZE GROQ LLM
# =====================================

@st.cache_resource
def get_llm():

    return ChatGroq(

        model="openai/gpt-oss-120b",

        api_key=GROQ_API_KEY,

        temperature=0,

        max_tokens=2048,

        reasoning_effort="medium"

    )


llm = get_llm()


# =====================================
# 3. INITIALIZE EMBEDDINGS
# =====================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(

        model_name="sentence-transformers/all-MiniLM-L6-v2"

    )


embeddings = get_embeddings()


# =====================================
# 4. PDF PROCESSING AND RETRIEVER
# =====================================

@st.cache_resource
def create_retriever(pdf_files):

    all_chunks = []
    resume_count = len(pdf_files)

    for resume_index, (filename, pdf_bytes) in enumerate(pdf_files):

        pdf_path = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=".pdf",
                delete=False
            ) as temp_file:

                temp_file.write(pdf_bytes)

                pdf_path = temp_file.name

            # Load PDF
            loader = PyPDFLoader(pdf_path)

            documents = loader.load()

            for document in documents:

                document.metadata["source"] = filename
                document.metadata["resume_index"] = resume_index

            # Split documents
            splitter = RecursiveCharacterTextSplitter(

                chunk_size=1000,

                chunk_overlap=200

            )

            chunks = splitter.split_documents(documents)

            if not chunks:

                raise ValueError(
                    f"No readable text found in {filename}."
                )

            all_chunks.extend(chunks)

        finally:

            if pdf_path and os.path.exists(pdf_path):

                os.remove(pdf_path)


    # Generate embeddings and create a shared FAISS index
    vectorstore = FAISS.from_documents(

        all_chunks,

        embeddings

    )

    # Retrieve relevant chunks from every resume, not just the closest overall.
    retrievers = [
        vectorstore.as_retriever(
            search_kwargs={
                "k": 3,
                "filter": {"resume_index": resume_index},
                "fetch_k": len(all_chunks)
            }
        )
        for resume_index in range(resume_count)
    ]

    return CombinedResumeRetriever(retrievers)


class CombinedResumeRetriever:

    def __init__(self, retrievers):

        self.retrievers = retrievers

    def invoke(self, question):

        return [
            document
            for retriever in self.retrievers
            for document in retriever.invoke(question)
        ]


# =====================================
# 5. BUILD MULTI-AGENT GRAPH
# =====================================

@st.cache_resource
def get_multi_agent():

    return build_multi_agent_graph()


multi_agent = get_multi_agent()


# =====================================
# 6. STREAMLIT PDF UPLOAD
# =====================================

uploaded_files = st.file_uploader(

    "Upload Resume PDFs",

    type=["pdf"],

    accept_multiple_files=True

)


if uploaded_files:

    try:

        with st.spinner(
            "Processing resumes and generating embeddings..."
        ):

            retriever = create_retriever(
                tuple(
                    (uploaded_file.name, uploaded_file.getvalue())
                    for uploaded_file in uploaded_files
                )
            )

        st.success(
            f"{len(uploaded_files)} resume(s) processed successfully!"
        )

        st.info(
            "Uploaded files: "
            + ", ".join(uploaded_file.name for uploaded_file in uploaded_files)
        )


        # =====================================
        # 7. ASK QUESTION
        # =====================================

        question = st.text_input(

            "Ask a question about the candidate",

            placeholder="Example: What are the technical skills?"

        )


        if question:

            initial_state = {

                "question": question,

                "retriever": retriever,

                "llm": llm,

                "route": "",

                "answer": "",

                "sources": []

            }


            # =====================================
            # 8. EXECUTE MULTI-AGENT WORKFLOW
            # =====================================

            with st.spinner(
                "Supervisor and specialist agents are working..."
            ):

                result = asyncio.run(
                    invoke_with_mcp(multi_agent, initial_state)
                )


            # =====================================
            # 9. DISPLAY RESULTS
            # =====================================

            st.subheader("Agent Execution")

            agent_names = {

                "resume": "Resume Agent",

                "skills": "Skills Agent",

                "experience": "Experience Agent"

            }

            st.info(
                f"Selected Agent: "
                f"{agent_names.get(result['route'], result['route'])}"
            )


            st.subheader("AI Generated Answer")

            st.write(result["answer"])


            # =====================================
            # 10. DISPLAY SOURCE DOCUMENTS
            # =====================================

            with st.expander("View Retrieved Resume Sources"):

                for doc in result["sources"]:

                    st.write(
                        f"Resume {doc.metadata.get('resume_index', 0) + 1}: "
                        f"{doc.metadata.get('source', 'Unknown file')}"
                    )

                    st.write(doc.page_content)

                    st.write(
                        "Page:",
                        doc.metadata.get("page", 0) + 1
                    )

                    st.divider()


            # =====================================
            # 11. DISPLAY LANGGRAPH WORKFLOW
            # =====================================

            with st.expander("View Agent Architecture"):

                st.code(
                    multi_agent.get_graph().draw_mermaid(),
                    language="mermaid"
                )

    except Exception as e:

        st.error(f"Application error: {e}")
