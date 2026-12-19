"""Command-line interface: build an index and ask questions."""
from __future__ import annotations

import argparse
import json

from src.generation import Generator
from src.indexing import DenseIndex, load_documents
from src.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal dense Retrieval-Augmented Generation demo")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="chunk documents, encode them, and save an index")
    build.add_argument("--input", required=True, help="JSONL file with text and optional source fields")
    build.add_argument("--output", default="artifacts/rag_index.pt")
    build.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    build.add_argument("--chunk-size", type=int, default=180)
    build.add_argument("--overlap", type=int, default=30)

    ask = commands.add_parser("ask", help="retrieve evidence and generate an answer")
    ask.add_argument("--index", default="artifacts/rag_index.pt")
    ask.add_argument("--question", required=True)
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--generator", default="google/flan-t5-small")

    args = parser.parse_args()
    if args.command == "build":
        index = DenseIndex(args.encoder)
        index.build(load_documents(args.input), args.chunk_size, args.overlap)
        index.save(args.output)
        print(f"Saved {len(index.texts)} chunks to {args.output}")
    else:
        index = DenseIndex.load(args.index)
        pipeline = RAGPipeline(index, Generator(args.generator))
        print(json.dumps(pipeline.answer(args.question, args.top_k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
