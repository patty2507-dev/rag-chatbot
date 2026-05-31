# ============================================================
# Generic PDF Chatbot — Streamlit UI
# Vector Store : ChromaDB
# Config       : config.py (change that file for new projects!)
# ============================================================
# Run from terminal with: streamlit run chatbot_app.py
# ============================================================

import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
# dotenv loads the .env file automatically
# This keeps API keys out of code and out of the UI
from dotenv import load_dotenv
load_dotenv()  # loads .env file into environment variables

# Import all settings from config.py
# Any change to config.py automatically reflects here
import config
# Always reload config fresh on every restart
# Prevents stale cached titles and settings
import importlib
importlib.reload(config)

# ============================================================
# PAGE CONFIGURATION — uses config values
# ============================================================
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="centered"
)

# ============================================================
# HEADER — uses config values
# ============================================================
st.title(f"{config.APP_ICON} {config.APP_TITLE}")
st.caption(config.APP_CAPTION)
st.divider()

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ Configuration")

    # API key loaded automatically from .env file
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        st.success("API Key loaded! ✅")
    else:
        st.error("❌ API Key not found in .env file!")

    st.divider()

    # Chunking strategy selector
    st.header("🔧 Chunking Strategy")
    chunking_strategy = st.radio(
        "Select chunking method:",
        ["Character Chunking", "Semantic Chunking"],
        help="Semantic chunking produces better quality but takes longer to load"
    )

    st.divider()

    # Show current config settings so user knows what's loaded
    st.header("📋 Current Config")
    st.caption(f"📁 PDF Folder : {config.PDF_FOLDER}")
    st.caption(f"🤖 LLM Model  : {config.LLM_MODEL}")
    st.caption(f"✂️  Chunk Size : {config.CHUNK_SIZE}")
    st.caption(f"🔍 Top K      : {config.TOP_K}")

    st.divider()

    # Clear conversation button
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.success("Conversation cleared!")

    st.divider()
    st.caption("Built with LangChain + OpenAI + ChromaDB")

# ============================================================
# STOP IF NO API KEY
# ============================================================
# Stop if no API key found in .env
if not api_key:
    st.error("❌ No API key found! Add OPENAI_API_KEY to your .env file")
    st.stop()

# ============================================================
# INITIALIZE MODELS — uses config values
# ============================================================
@st.cache_resource
def load_embeddings():
    """Load OpenAI embeddings model — cached after first load"""
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)

@st.cache_resource
def load_llm():
    """Load GPT model — cached after first load"""
    return ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE
    )

embeddings = load_embeddings()
llm        = load_llm()

# ============================================================
# LOAD CHROMADB VECTOR STORE — uses config values
# ============================================================
@st.cache_resource
def load_vector_store(strategy):
    """
    Load ChromaDB vector store based on chunking strategy.
    All settings come from config.py
    """

    # Choose paths from config based on strategy
    if strategy == "Semantic Chunking":
        chroma_path     = config.CHROMA_PATH_SEMANTIC
        collection_name = config.COLLECTION_SEMANTIC
    else:
        chroma_path     = config.CHROMA_PATH_CHARACTER
        collection_name = config.COLLECTION_CHARACTER

    # Load from disk if already exists
    if os.path.exists(chroma_path) and os.listdir(chroma_path):
        vs = Chroma(
            persist_directory=chroma_path,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        st.sidebar.success(f"📂 Loaded ChromaDB ({vs._collection.count()} chunks)")
        return vs

    # Check pdfs folder exists — path comes from config
    if not os.path.exists(config.PDF_FOLDER):
        st.error(f"❌ PDF folder '{config.PDF_FOLDER}' not found!")
        st.stop()

    # Load all PDFs from config folder
    loader = DirectoryLoader(
        config.PDF_FOLDER,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    all_pages = loader.load()

    if not all_pages:
        st.error(f"❌ No PDFs found in '{config.PDF_FOLDER}' folder!")
        st.stop()

    # Show loaded PDFs in sidebar
    pdf_sources = sorted(set([
        os.path.basename(doc.metadata['source'])
        for doc in all_pages
    ]))
    st.sidebar.success(f"📚 Loaded {len(pdf_sources)} PDF(s), {len(all_pages)} pages total")
    for pdf in pdf_sources:
        st.sidebar.caption(f"  ✅ {pdf}")

    # Chunk using config values
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    all_chunks = splitter.split_documents(all_pages)

    # Build ChromaDB
    vs = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=chroma_path,
        collection_name=collection_name
    )
    st.sidebar.info(f"✅ Built ChromaDB with {vs._collection.count()} chunks")
    return vs

# Load vector store
with st.spinner("Loading knowledge base... ⏳"):
    vector_store = load_vector_store(chunking_strategy)

# ============================================================
# SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role"   : "assistant",
            "content": config.WELCOME_MESSAGE
        }
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ============================================================
# RAG FUNCTION — uses config values
# ============================================================
def get_rag_response(question):
    """
    Complete RAG pipeline using config settings:
    1. Retrieve top K chunks from ChromaDB
    2. Build prompt using BOT_PERSONA from config
    3. Generate answer with GPT
    4. Return answer with citations
    """

    # Step 1 — Retrieve — TOP_K comes from config
    relevant_chunks = vector_store.similarity_search(question, k=config.TOP_K)
    context = "\n\n---\n\n".join([chunk.page_content for chunk in relevant_chunks])

    # Extract page numbers safely
    page_numbers = sorted(set([
        chunk.metadata.get('page', 0) + 1
        for chunk in relevant_chunks
        if chunk.metadata.get('page') is not None
    ])) or ["N/A"]

    # Extract source PDF filenames
    pdf_sources = sorted(set([
        os.path.basename(chunk.metadata.get('source', 'Unknown'))
        for chunk in relevant_chunks
    ]))

    # Step 2 — System message uses BOT_PERSONA from config
    system_message = SystemMessage(content=config.BOT_PERSONA)

    # Step 3 — Human message with context and question
    human_message = HumanMessage(content=f"""
    CONTEXT FROM DOCUMENTS:
    {context}

    QUESTION:
    {question}
    """)

    # Step 4 — Send to GPT with full conversation history
    all_messages = [system_message] + st.session_state.chat_history + [human_message]
    response     = llm.invoke(all_messages)

    # Step 5 — Update memory
    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=response.content))

    return response.content, page_numbers, pdf_sources

# ============================================================
# CHAT INPUT
# ============================================================
if user_input := st.chat_input("Ask a question about your documents..."):

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate and display response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... ⏳"):
            answer, pages, sources = get_rag_response(user_input)

        st.markdown(answer)
        st.caption(f"📄 Pages {pages} | 📁 {', '.join(sources)} | 🔧 {chunking_strategy}")

    # Save to history
    st.session_state.messages.append({
        "role"   : "assistant",
        "content": f"{answer}\n\n*📄 Pages {pages} | 📁 {', '.join(sources)}*"
    })