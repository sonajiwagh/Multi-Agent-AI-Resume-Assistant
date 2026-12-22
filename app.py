
import streamlit as st
import os
import tempfile

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agents.supervisor import build_multi_agent_graph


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
def create_retriever(pdf_bytes):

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


        # Split documents
        splitter = RecursiveCharacterTextSplitter(

            chunk_size=1000,

            chunk_overlap=200

        )

        chunks = splitter.split_documents(documents)

        if not chunks:

            raise ValueError(
                "No readable text found in the PDF."
            )


        # Generate embeddings and create FAISS
        vectorstore = FAISS.from_documents(

            chunks,

            embeddings

        )


        # Create retriever
        retriever = vectorstore.as_retriever(

            search_kwargs={"k": 3}

        )

        return retriever

    finally:

        if pdf_path and os.path.exists(pdf_path):

            os.remove(pdf_path)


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

uploaded_file = st.file_uploader(

    "Upload your Resume PDF",

    type=["pdf"]

)


if uploaded_file:

    try:

        with st.spinner(
            "Processing PDF and generating embeddings..."
        ):

            retriever = create_retriever(
                uploaded_file.getvalue()
            )

        st.success("PDF processed successfully!")

        st.info(
            f"Uploaded file: {uploaded_file.name}"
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

                result = multi_agent.invoke(
                    initial_state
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

            with st.expander("View Retrieved PDF Sources"):

                for doc in result["sources"]:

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
