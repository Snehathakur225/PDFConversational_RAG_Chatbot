"""Extract the single PDF and save local Chroma embeddings."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "concepts_of_physics_by_h.c._verma_volume_1.pdf"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hcverma_local"
EMBEDDING_BATCH_SIZE = 100

if not PDF_PATH.is_file():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

reader = PdfReader(str(PDF_PATH))
documents = []
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    if text.strip():
        documents.append(
            Document(
                page_content=text,
                metadata={"source": PDF_PATH.name, "page": page_number},
            )
        )

if not documents:
    raise RuntimeError("No readable text found in the PDF.")

# Larger chunks reduce indexing time while retaining overlap for context.
splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)
chunks = splitter.split_documents(documents)
# A separate collection keeps local vectors separate from the old OpenAI/Gemini indexes.
# Chroma uses its built-in local embedding model when embedding_function=None.
# Clear this local-only collection so rerunning after a failed/interrupted
# indexing attempt cannot leave duplicate or incomplete document chunks.
vectorstore = Chroma(
    persist_directory=str(DB_PATH),
    embedding_function=None,
    collection_name=COLLECTION_NAME,
)
vectorstore.delete_collection()
vectorstore = Chroma(
    persist_directory=str(DB_PATH),
    embedding_function=None,
    collection_name=COLLECTION_NAME,
)

for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
    batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
    vectorstore.add_documents(batch)
    completed = min(start + len(batch), len(chunks))
    print(f"Indexed {completed}/{len(chunks)} chunks.", flush=True)

print(f"Read {len(documents)} pages and created {len(chunks)} chunks.")
print(f"Local embeddings saved to {DB_PATH} (collection: {COLLECTION_NAME}).")
