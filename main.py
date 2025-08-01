import os
from dotenv import load_dotenv
from typing import Optional, List

from fastapi import FastAPI, Request, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

# LangChain-related imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# --- Load environment variables ---
load_dotenv()

API_BEARER_TOKEN = os.getenv("API_BEARER_TOKEN", "c61acf6dfe00a39f662ac0e4c9dbebf0700f169710c2e07dd95e56636418ab65")
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is not set. Please add it to your .env file.")

# --- API Authentication ---
security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.scheme != "Bearer" or credentials.credentials != API_BEARER_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token"
        )
    return credentials

# --- Pydantic Models ---
class QueryRequest(BaseModel):
    documents: Optional[str] = None  # Optional for compatibility with platform
    questions: List[str]

class QueryResponse(BaseModel):
    answers: List[str]

# --- FastAPI App ---
app = FastAPI(title="Intelligent Query–Retrieval System (Google Gemini)")

# --- Load and preprocess PDF ---
PDF_PATH = "policy.pdf"
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"{PDF_PATH} not found. Please add it to your project directory.")

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(documents)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vector_store = FAISS.from_documents(docs, embeddings)

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever()
)

# --- POST Endpoint ---
@app.post("/api/v1/hackrx/run", response_model=QueryResponse, dependencies=[Depends(verify_token)])
async def run_submission(request: QueryRequest):
    try:
        answers = []
        for question in request.questions:
            result = qa_chain.invoke({"query": question})
            answers.append(result["result"])
        return {"answers": answers}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

# --- Root endpoint ---
@app.get("/", include_in_schema=False)
def root():
    return {"message": "API is running. See /docs for documentation."}
