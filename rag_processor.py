# rag_processor.py
import os
import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from embeddings import get_local_embeddings
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "/Users/krypton/Clara/db/files_db"
embeddings = get_local_embeddings()


def add_pdfs(pdf_paths):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)

    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"File not found: {pdf_path}")
            continue
        print(f"Processing {pdf_path}...")
        loader = PyPDFLoader(pdf_path)
        docs = loader.load_and_split(splitter)

        for i, doc in enumerate(docs):
            doc.metadata["source"] = pdf_path
            doc.metadata["id"] = f"{pdf_path}:{doc.metadata.get('page', 0)}:{i}"

        texts = [d.page_content for d in docs]
        metadatas = [d.metadata for d in docs]
        ids = [d.metadata["id"] for d in docs]

        db.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        print(f"Added {len(docs)} chunks from {pdf_path}")

    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag_processor.py <file1.pdf> <file2.pdf> ...")
        sys.exit(1)
    add_pdfs(sys.argv[1:])