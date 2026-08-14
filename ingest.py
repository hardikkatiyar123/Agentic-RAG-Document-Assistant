import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import Config

def ingest_data(file_path: str):
    print(f"Loading document: {file_path}")
    loader = TextLoader(file_path)
    docs = loader.load()

    print("Splitting document into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    splits = text_splitter.split_documents(docs)
    print(f"Created {len(splits)} chunks.")

    print(f"Initializing embedding model: {Config.EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)

    print("Storing embeddings in Chroma vector store...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=Config.CHROMA_PERSIST_DIRECTORY
    )
    print("Ingestion complete!")

if __name__ == "__main__":
    sample_file = "sample_data.txt"
    if os.path.exists(sample_file):
        ingest_data(sample_file)
    else:
        print(f"Error: {sample_file} not found.")
