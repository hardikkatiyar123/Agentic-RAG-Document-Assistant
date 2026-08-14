import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    
    # Embedding config
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CHROMA_PERSIST_DIRECTORY = "./chroma_db"
    
    # Chunking config
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Retrieval config
    TOP_K = 3
