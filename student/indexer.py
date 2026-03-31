import json
from pathlib import Path
from typing import Any

import bm25s
import os
import ast
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .data_models import MinimalSource
from .exceptions import LLMException
from tqdm import tqdm


def chunk_file(
    path: str, corpus: list[str], index_map: dict[str,
                                                  dict[str, Any]],
    chunk_size: int = 2000
) -> None:  # chunk size max 2000 chars
    """
    Subdivides an individual file contents based on format specifications into
    text passages.

    Args:
        path (str): Specific file location traversing raw dependencies.
        corpus (list[str]): The active document pool holding content outputs.
        index_map (dict): Mapping relating files to inner block
        representations.
        chunk_size (int, optional): The threshold limit context limits to abide
        on default boundaries. Defaults to 2000.

    Raises:
        LLMException: Invalid file read state access triggers parsing failures
        locally.
    """
    if "." not in path:
        raise LLMException(f"Invalid/Unknown file extension: {path}")
    ext = path.split(".")[-1].lower()
    if ext not in ["py", "md", "txt"]:
        return
    try:
        with open(path, "r") as f:
            text = f.read()
        start_idx = len(corpus)
        match ext:
            case _ if ext == "md" or ext == "txt":
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=int(0.1 * chunk_size),
                    add_start_index=True,
                )
                docs = splitter.create_documents([text])
                index_map[path] = {
                    "start": start_idx,
                    "end": start_idx + len(docs),
                    "chunks": [],
                }
                for i, doc in enumerate(docs):
                    start_char = doc.metadata.get("start_index", 0)
                    corpus += [doc.page_content]
                    index_map[path]["chunks"].append(
                        {
                            "start": start_char,
                            "end": start_char + len(doc.page_content),
                        }
                    )
            case "py":
                tree = ast.parse(text)
                lines = text.splitlines()

                chunks: list[dict[str, Any]] = []
                for node in ast.walk(tree):
                    if isinstance(
                        node,
                        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                    ):
                        start_line = node.lineno - 1
                        end_line = node.end_lineno

                        chunk_text = "\n".join(lines[start_line:end_line])

                        start_char = sum(
                            len(line) + 1 for line in lines[:start_line]
                        )
                        end_char = start_char + len(chunk_text)

                        chunks.append(
                            {
                                "start": start_char,
                                "end": end_char,
                                "content": f"""File: {path}
Class/Function: {node.name}

{chunk_text}""",
                            }
                        )

                index_map[path] = {
                    "start": start_idx,
                    "end": start_idx + len(chunks),
                    "chunks": [],
                }

                for chunk in chunks:
                    corpus.append(chunk["content"])
                    index_map[path]["chunks"].append(
                        {"start": chunk["start"], "end": chunk["end"]}
                    )
            case _:
                return
    except Exception as e:
        raise LLMException(f"Could not open file: '{path}', reason: {e}")


def gather_files(path: str) -> list[str]:
    """
    Scans internal repository directories systematically storing relevant files
    structure.

    Args:
        path (str): Represents top level directory entry reading.

    Returns:
        list[str]: Collection holding gathered matching system objects.
    """
    files = []
    for root, _, filenames in os.walk(path):
        for filename in filenames:
            full_path = os.path.join(root, filename)
            files.append(full_path)
    return files


def index_files(path: str, chunk_size: int = 2000) -> None:
    """
    Ingests codebase datasets locally producing mapped BM25 components globally
    tracking references.

    Args:
        path (str): Repository destination handling context scanning targets.
        chunk_size (int, optional): Limits splitting sizes generating
        boundaries. Defaults to 2000.

    Raises:
        LLMException: Failed access state storing index details logically on
        disk locations.
    """
    output_dir = "data/processed/bm25_index"
    corpus: list[str] = []
    index_map: dict[str, dict[str, Any]] = {}

    files = gather_files(path)

    for file_path in tqdm(files, desc="Chunking files"):
        chunk_file(file_path, corpus, index_map, chunk_size)

    corpus_tokens = bm25s.tokenize(corpus)
    retriever = bm25s.BM25(corpus=corpus)
    retriever.index(corpus_tokens)
    retriever.save(output_dir)

    Path("./data/processed/chunks/chunks.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    try:
        with open("./data/processed/chunks/chunks.json", "w") as f:
            json.dump(index_map, f, indent=4)
    except Exception:
        raise LLMException("Could not write chunks manifest")

    print(f"\nIngestion complete! Indices saved under {output_dir}")


def retrieve_chunks(
    query: str, found_files: list[MinimalSource], k: int = 3
) -> list[str]:
    """
    Looks up related content utilizing the stored indexing system for
    answering systems directly.

    Args:
        query (str): A natural language representation processing logic
        targets.
        found_files (list[MinimalSource]): Global tracker populating mapped
        dependencies found.
        k (int, optional): Retrieval bounds. Defaults to 3.

    Returns:
        list[str]: Formatted data content holding context answers.

    Raises:
        LLMException: Missing index dependency loading states block lookup
        triggers.
    """
    try:
        retriever = bm25s.BM25.load(
            "data/processed/bm25_index", load_corpus=True
        )
        query_tokens = bm25s.tokenize(query)
        docs, scores = retriever.retrieve(query_tokens, k=k)
        chunks_ids = []
        with open("./data/processed/chunks/chunks.json") as f:
            data = json.load(f)
            for path, d in data.items():
                start = d.get("start", 0)
                end = d.get("end", 0)
                for chunk_id in [
                    chunk["id"]
                    for chunk in docs[0]
                    if chunk["id"] not in chunks_ids
                ]:
                    if start <= chunk_id < end:
                        chunk_indexes = d.get("chunks", [])[chunk_id - start]
                        relative_start = chunk_indexes.get("start", 0)
                        relative_end = chunk_indexes.get("end", 0)
                        found_files.append(
                            MinimalSource(
                                file_path=path,
                                first_character_index=relative_start,
                                last_character_index=relative_end,
                            )
                        )
                        chunks_ids.append(chunk_id)
        return [doc["text"] for doc in docs[0]]
    except Exception:
        raise LLMException("Could not find indexed chunks, \
please run index command before")
