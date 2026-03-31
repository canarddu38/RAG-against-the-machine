*This project has been created as part of the 42 curriculum by julcleme.*

# RAG-against-the-machine

## Description
This project implements a complete Retrieval-Augmented Generation (RAG) pipeline designed to ingest, query, and answer questions based on the `vLLM` repository's codebase and documentation. The goal is to build a searchable knowledge base capable of retrieving precise context and passing it to a locally-run Large Language Model (Qwen/Qwen3-0.6B) to generate accurate, natural language answers in a structured JSON format. 

## Instructions
**Prerequisites:** Python 3, `uv` (recommended for dependency management).

**Installation:**
```bash
make install
```

**Execution:**
The system provides a Command-Line Interface (CLI) built with Python Fire. All commands are run via the `student` module.

## System Architecture
The RAG pipeline operates through three distinct stages:
1. **Indexer:** Ingests the `vLLM` repository, processes files based on their type (Markdown or Python), applies intelligent chunking, and builds an offline search index (stored locally for rapid < 5-minute retrieval).
2. **Retriever:** Processes incoming queries, vectorizes them, and performs a semantic/sparse search against the indexed knowledge base to fetch the Top-K most relevant snippets.
3. **Generator:** Feeds the user query along with the retrieved context into the Qwen/Qwen3-0.6B model to produce a coherent answer formatted as a Pydantic-validated JSON.

## Chunking Strategy
The system processes and segments code and text dynamically:
- **Python Code:** Segments are created using logic-aware chunking (e.g., keeping functions/classes intact where possible).
- **Text/Markdown Documentation:** Uses structural chunking, splitting on headings and paragraph structures.
- **Constraints:** The maximum chunk size is strictly limited to 2000 characters to comply with model context limits, and is configurable dynamically via a CLI argument.

## Retrieval Method
The retrieval engine utilizes a BM25 (or TF-IDF) algorithmic implementation to rank and retrieve documents. It scores the relevance of segments based on term frequency and inverse document frequency. Each retrieved result correctly maps back to its original `file_path` alongside explicit character indices (`first_character_index`, `last_character_index`).

## Performance Analysis
The system's retrieval quality is actively evaluated using **Recall@K** metrics. 
- **Target Metrics:** The implementation requires at least a 55% recall@5 on documentation questions and 45% on code questions.
- A retrieved snippet is considered successfully "found" if it maintains at least a 5% character overlap with the correct ground truth annotations. 

## Design Decisions
- **CLI Interface:** `Python Fire` was chosen to rapidly build out all interaction features (`index`, `search`, `answer`, `evaluate`) minimizing boilerplate.
- **Pre-computed Indices:** Real-time retrieval is enhanced by pre-computing indices and vocabulary mappings (stored in `data/processed/bm25_index/`) natively, allowing the system to answer queries in under 2 seconds.

## Challenges Faced
- **Context Constraints:** Fitting rich code structures into the limited context window of a 0.6B parameter model required strict, logical, and robust code-chunking.
- **Relevance Mapping:** Tuning over code files vs. documentation required finding algorithmic balances (e.g., BM25 hyperparameter tuning) that respect the different vocabularies and structures of Python functions vs. Markdown guides.

## Example Usage

```bash
# 1. Index the repository
uv run python3 -m student index --max_chunk_size 2000

# 2. Search for a single query to retrieve code
uv run python3 -m student search --query "How do I allocate the block pool?"

# 3. Batch process dataset questions and output search results
uv run python3 -m student search_dataset --dataset_path data/datasets/public/UnansweredQuestions/dataset_code_public.json --save_directory "./output"

# 4. Answer a single question dynamically using the LLM with context
uv run python3 -m student answer --query "Explain the Prefix Caching mechanism."

# 5. Process and answer an entire dataset
uv run python3 -m student answer_dataset --student_search_results_path ./output/dataset_code_public.json --save_directory "./output"

# 6. Evaluate the system's Recall@K against ground truth
uv run python3 -m student evaluate --student_answer_path ./output/dataset_docs_public.json
```

## Resources
- [Okapi BM25 Ranking](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Retrieval-Augmented Generation for Knowledge-Intensive Tasks](https://arxiv.org/abs/2005.11401)
- [Qwen Model Documentation](https://github.com/QwenLM/Qwen)
- **AI Usage:** Generative AI solutions and LLM code-assistants were utilized during development for scaffolding boilerplate logic, crafting regex constraints for chunking, and troubleshooting Python module imports. The Qwen/Qwen3-0.6B AI model drives the generation mechanics of the actual pipeline.