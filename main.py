"""Ask questions about the indexed single PDF using Gemini and Chroma."""

import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hcverma_local"
CHAT_MODEL = "gemini-3.5-flash-lite"

load_dotenv(BASE_DIR / ".env")
if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
if not DB_PATH.exists():
    raise RuntimeError("Local index not found. Run `python prepareknowledgebase.py` first.")

vectorstore = Chroma(
    persist_directory=str(DB_PATH),
    embedding_function=None,
    collection_name=COLLECTION_NAME,
)
if vectorstore._collection.count() == 0:
    raise RuntimeError("Local PDF index is empty. Run `python prepareknowledgebase.py` first.")

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0,
    thinking_level="minimal",
)
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant. Answer using only the provided document context.
If the answer is not in the context, say: "I could not find this information in the provided document."

Context:
{context}

Previous conversation:
{history}

Question:
{question}

Answer:
""")


def chatbot(message, history):
    docs = retriever.invoke(message)
    context = "\n\n".join(doc.page_content for doc in docs)
    chat_history = "\n".join(
        f"{item.get('role', 'unknown')}: {item.get('content', '')}"
        for item in (history or [])
        if isinstance(item, dict)
    )
    response = llm.invoke(prompt.invoke({
        "context": context,
        "history": chat_history,
        "question": message,
    }))
    answer = response.content
    if isinstance(answer, list):
        answer = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in answer)
    pages = sorted({doc.metadata.get("page") for doc in docs if doc.metadata.get("page")})
    if pages:
        answer += "\n\nSources: " + ", ".join(f"Page {page}" for page in pages)
    return answer


demo = gr.ChatInterface(
    fn=chatbot,
    title="RAG Based PDF Chatbot",
    description="Ask questions from your single PDF document.",
)

if __name__ == "__main__":
    demo.launch()
