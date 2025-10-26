# backend/main.py

import os
from typing import TypedDict
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langgraph.graph import StateGraph, END
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# -------------------------------------------------
# 1. SETUP & KNOWLEDGE BASE (LOADING FROM DISK)
# -------------------------------------------------

# Initialize Models and Tools
# This connects to the Ollama model running in the background
llm = ChatOllama(model="llama3")

# Load the Vector Database from the local file system
print("Loading FAISS index from local storage...")
if not os.path.exists("faiss_index"):
    raise FileNotFoundError("The 'faiss_index' directory was not found. Please run 'build_vectordb.py' first.")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = vector_store.as_retriever()
print("FAISS index loaded successfully.")

# -------------------------------------------------
# 2. AGENT GRAPH DEFINITION
# -------------------------------------------------

class AgentState(TypedDict):
    question: str
    context: str
    response: str

def retrieve_from_kb(state: AgentState):
    print("---NODE: RETRIEVE FROM KB---")
    question = state["question"]
    documents = retriever.invoke(question)
    state["context"] = "\n".join([doc.page_content for doc in documents])
    return state

def generate_response(state: AgentState):
    print("---NODE: GENERATE RESPONSE---")
    prompt = f"""You are an expert math professor. Use the following context to provide a clear, step-by-step solution to the question. If the context is not relevant, say you don't have enough information.
    Context: {state['context']}
    Question: {state['question']}
    Solution:
    """
    response_message = llm.invoke(prompt)
    state["response"] = response_message.content
    return state

workflow = StateGraph(AgentState)
workflow.add_node("retrieve_from_kb", retrieve_from_kb)
workflow.add_node("generate_response", generate_response)

workflow.set_entry_point("retrieve_from_kb")
workflow.add_edge("retrieve_from_kb", "generate_response")
workflow.add_edge("generate_response", END)
math_agent_app = workflow.compile()

# -------------------------------------------------
# 3. FASTAPI SERVER
# -------------------------------------------------
app = FastAPI(title="Local Math Agent API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_agent(request: QueryRequest):
    inputs = {"question": request.question}
    # This may be slower than the API version as it runs on your computer
    final_state = math_agent_app.invoke(inputs)
    return {"solution": final_state.get("response", "No response generated.")}