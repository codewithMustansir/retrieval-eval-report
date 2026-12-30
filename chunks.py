#!/usr/bin/env python3
#load documents and chunk them, then print the stable chunk IDs for the current document collection
import argparse
from pathlib import Path
from src.loader import load_documents
from src.chunker import chunk_documents

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="List stable chunk IDs for the current document collection.")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()
    documents = load_documents(ROOT / "data")
    chunks = chunk_documents(documents, args.chunk_size, args.overlap)
    print(f"Documents: {len(documents)} | Chunks: {len(chunks)}")
    for chunk in chunks:
        print(f"{chunk['chunk_id']}\t{chunk['source']}\t{len(chunk['text'])} chars")

if __name__ == "__main__":
    main()
