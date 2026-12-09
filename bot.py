"""Multi-PDF RAG chatbot using local Chroma embeddings and Gemini chat."""
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path


# Reuse this project's dependencies when bot.py is launched from Explorer or
# from an IDE configured with a different Python interpreter.
PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_PYTHON = PROJECT_DIR / ".venv1" / "Scripts" / "python.exe"
if os.name == "nt" and PROJECT_PYTHON.is_file():
    current_python = Path(sys.executable).resolve()
    project_python = PROJECT_PYTHON.resolve()
    if current_python != project_python:
        # A .py file can be associated with pythonw.exe, which has no console.
        # Start a visible console in that case so startup/runtime errors remain
        # readable while the Gradio app is running.
        has_console = bool(__import__("ctypes").windll.kernel32.GetConsoleWindow())
        if not has_console:
            subprocess.Popen(
                [str(project_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                cwd=str(PROJECT_DIR),
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
            raise SystemExit(0)
        os.execv(
            str(project_python),
            [str(project_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        )

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DB_DIR = BASE_DIR / "chromadb"
COLLECTION_NAME = "multi_pdf_local"
CHAT_MODEL = "gemini-3.5-flash-lite"

load_dotenv(BASE_DIR / ".env")
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY in the .env file.")

llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0,
    thinking_level="minimal",
)

# With no LangChain embedding object, Chroma uses its local default embedding
# function. This avoids Gemini embedding API quota and keeps old OpenAI vectors
# in the original collection separate.
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(DB_DIR),
    embedding_function=None,
)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions about the uploaded PDFs.
Use only the supplied context. If the context does not contain the answer, say:
"I could not find this information in the uploaded documents."

Context:
{context}

Previous conversation:
{history}

Question:
{question}

Answer:
""")


def index_pdfs(files):
    """Read the selected PDFs and replace the local multi-PDF index."""
    global vectorstore, retriever

    if not files:
        return "Please upload at least one PDF first."

    documents = []
    filenames = set()
    errors = []
    for uploaded_file in files:
        file_path = (
            getattr(uploaded_file, "path", None)
            or getattr(uploaded_file, "name", None)
            or uploaded_file
        )
        file_path = Path(file_path)
        filename = file_path.name
        try:
            reader = PdfReader(str(file_path))
            extracted_pages = 0
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": filename, "page": page_number},
                        )
                    )
                    extracted_pages += 1
            if extracted_pages:
                filenames.add(filename)
            else:
                errors.append(f"{filename}: no readable text")
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if not documents:
        details = "\n".join(errors)
        return "No readable PDF text found." + (f"\n{details}" if details else "")

    # Use larger chunks to reduce local embedding work for large PDFs.
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)
    chunks = splitter.split_documents(documents)

    # Start fresh so an interrupted/repeated indexing run cannot duplicate data.
    try:
        vectorstore.delete_collection()
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(DB_DIR),
            embedding_function=None,
        )
        retriever = vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        batch_size = 1000
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [str(uuid.uuid4()) for _ in batch]
            vectorstore.add_documents(batch, ids=ids)
            logger.info("Indexed %s/%s chunks", min(start + len(batch), len(chunks)), len(chunks))
    except Exception as exc:
        logger.exception("PDF indexing failed")
        return f"Indexing failed ({type(exc).__name__}): {exc}"

    status = (
        f"Indexed {len(filenames)} PDF(s), {len(documents)} text pages, "
        f"and {len(chunks)} chunks. Documents: {', '.join(sorted(filenames))}"
    )
    if errors:
        status += "\nSkipped/unreadable files: " + "; ".join(errors)
    return status


def chatbot(message, history):
    if vectorstore._collection.count() == 0:
        return "Upload PDF files and click **Index Documents** before asking a question."

    docs = retriever.invoke(message)
    context = "\n\n".join(doc.page_content for doc in docs)
    previous_history = "\n".join(
        f"{item.get('role', 'unknown')}: {item.get('content', '')}"
        for item in (history or [])
        if isinstance(item, dict)
    )
    response = llm.invoke(
        prompt.invoke({
            "context": context,
            "history": previous_history,
            "question": message,
        })
    )

    answer = response.content
    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in answer
        )

    sources = sorted({
        f"{doc.metadata.get('source', 'PDF')} (page {doc.metadata['page']})"
        for doc in docs
        if doc.metadata.get("page")
    })
    if sources:
        answer += "\n\nSources: " + ", ".join(sources)
    return answer


def respond(message, history):
    if not message or not message.strip():
        return history or [], ""
    history = history or []
    try:
        answer = chatbot(message, history)
    except Exception as exc:
        logger.exception("Chat request failed")
        answer = f"Request failed ({type(exc).__name__}): {exc}"
    updated_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return updated_history, ""


with gr.Blocks(title="Multi-PDF RAG Chatbot") as demo:
    gr.Markdown("# Multi-PDF Conversational RAG Chatbot")
    gr.Markdown(
        "Upload one or more PDFs, index them locally, then ask questions across them."
    )
    with gr.Row():
        pdf_files = gr.Files(
            label="Upload PDF Documents",
            file_count="multiple",
            file_types=[".pdf"],
            type="filepath",
        )
        index_button = gr.Button("Index Documents", variant="primary")
    indexing_status = gr.Textbox(label="Indexing Status", interactive=False)
    index_button.click(fn=index_pdfs, inputs=pdf_files, outputs=indexing_status)

    gr.Markdown("## Ask Questions")
    # Gradio 6 uses message dictionaries by default; it removed the old `type` arg.
    chatbot_ui = gr.Chatbot(height=450)
    user_input = gr.Textbox(
        placeholder="Ask a question about the uploaded PDFs...",
        label="Your Question",
    )
    send_button = gr.Button("Send", variant="primary")
    send_button.click(
        fn=respond,
        inputs=[user_input, chatbot_ui],
        outputs=[chatbot_ui, user_input],
    )
    user_input.submit(
        fn=respond,
        inputs=[user_input, chatbot_ui],
        outputs=[chatbot_ui, user_input],
    )


if __name__ == "__main__":
    # Let Gradio choose the next available port if its default is occupied or reserved.
    demo.launch(server_name="127.0.0.1", inbrowser=True)
