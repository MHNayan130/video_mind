import os
from langchain_chroma import Chroma
from langchain_community.embedding import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHROMA_DIR = "vector_db"
COLLECTION_NAME = "metting_transcripts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def get_embedding():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
     )
    
def build_vector_store(transcript : str) -> Chroma:
    print("Building vector store...")
    
    spilter = RecursiveCharacterTextSplitter(\
        chunk_size=500, 
        chunk_overlap=50
        )
    chunks = spilter.split_text(transcript)
    
    docs =[
        Document(page_content=chunk, metadata={'chunk_index': i}) 
        for i, chunk in enumerate(chunks)
    ]
    
    embedding = get_embedding()
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )
    return vector_store

def load_vector_store() -> Chroma:
    embedding = get_embedding()
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embedding
    )
    return vector_store

def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(
        search_type= "similarity",
        search_kwargs={"k": k}
        )
    
 