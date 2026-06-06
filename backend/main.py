# backend/main.py
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

app = FastAPI(title="Domain Knowledge Co-Pilot API")
# Allow your Frontend to talk to your Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Local Models
Settings.llm = Ollama(model="llama3", request_timeout=120.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Initialize Vector Database
chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_or_create_collection("masai_project_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = None

class QueryRequest(BaseModel):
    question: str

@app.on_event("startup")
def load_and_index_data():
    global index
    # Auto-index files inside backend/data folder on startup
    if chroma_collection.count() == 0:
        if os.path.exists("./data") and os.listdir("./data"):
            documents = SimpleDirectoryReader("./data").load_data()
            index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
            print("🚀 Documents successfully indexed locally!")
        else:
            print("⚠️ Warning: Data folder is empty. Drop PDFs into backend/data/")
    else:
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        print("💾 Loaded indexed vectors securely from disk.")

@app.post("/ask")
def ask_copilot(payload: QueryRequest):
    global index
    if not index:
        raise HTTPException(status_code=400, detail="No documents have been indexed yet.")
    
    query_engine = index.as_query_engine(similarity_top_k=3)
    response = query_engine.query(payload.question)
    return {"answer": str(response)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)