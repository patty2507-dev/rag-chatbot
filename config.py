# ============================================================
# config.py — Central Configuration File
# ============================================================
# This is the ONLY file you need to change when using this
# chatbot for a new project or new set of PDFs!
#
# HOW TO USE FOR A NEW PROJECT:
#   1. Drop your PDFs into the folder specified in PDF_FOLDER
#   2. Update APP_TITLE and APP_CAPTION to match your project
#   3. Update BOT_PERSONA to match your domain
#   4. Delete old chroma_db folders so it rebuilds fresh
#   5. Run: streamlit run chatbot_app.py
# ============================================================

# ============================================================
# APP SETTINGS
# Controls what appears in the browser tab and page header
# ============================================================
APP_TITLE   = "Payjoy DTP Assist"
APP_CAPTION = "Ask me anything about the DTPs in the knowledge base!"
APP_ICON    = " "

# ============================================================
# PDF SETTINGS
# PDF_FOLDER : folder where your PDFs are stored
#              Change this path for different projects
# ============================================================
PDF_FOLDER = "pdfs"

# ============================================================
# MODEL SETTINGS
# LLM_MODEL        : GPT model to use for answering questions
# EMBEDDING_MODEL  : OpenAI model to convert text to vectors
# TEMPERATURE      : 0 = precise/factual, 1 = creative
# ============================================================
LLM_MODEL       = "gpt-4o-mini"   # cheaper and fast — good for Q&A
EMBEDDING_MODEL = "text-embedding-ada-002"
TEMPERATURE     = 0                # keep at 0 for factual policy documents

# ============================================================
# CHUNKING SETTINGS
# CHUNK_SIZE    : max characters per chunk
# CHUNK_OVERLAP : shared characters between consecutive chunks
# ============================================================
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200

# ============================================================
# VECTOR STORE SETTINGS
# Folder names where ChromaDB saves its data
# Change these if you want separate databases per project
# ============================================================
CHROMA_PATH_CHARACTER = "chroma_db_character"
CHROMA_PATH_SEMANTIC  = "chroma_db_semantic"
COLLECTION_CHARACTER  = "character_collection"
COLLECTION_SEMANTIC   = "semantic_collection"

# ============================================================
# RETRIEVAL SETTINGS
# TOP_K : number of chunks retrieved per question
#         Higher = more context but slower and costs more
#         Lower  = faster but may miss some information
# ============================================================
TOP_K = 4

# ============================================================
# BOT PERSONA
# This is the system prompt that controls chatbot behaviour
# Customize this for your specific domain and use case!
#
# EXAMPLES:
# HR Chatbot       : "You are an HR assistant helping employees..."
# Legal Chatbot    : "You are a legal document assistant..."
# Finance Chatbot  : "You are a financial policy assistant..."
# ============================================================
BOT_PERSONA = """
You are a helpful assistant with access to a knowledge base of documents.
You remember the full conversation history with the user.

RULES YOU MUST FOLLOW:
1. Answer ONLY using the provided context and conversation history
2. Use conversation history to understand follow up questions
3. If the answer is not in the context, say exactly:
   "I don't have that information in the loaded documents"
4. Be precise and factual — never guess or make up information
5. Keep answers concise and easy to understand
6. Always include relevant numbers, percentages, and amounts when present
7. If multiple documents contain relevant info, synthesize them together
"""

# ============================================================
# WELCOME MESSAGE
# First message the chatbot shows when app loads
# ============================================================
WELCOME_MESSAGE = "Hello! 👋 I'm your document assistant. Ask me anything about the loaded documents!"