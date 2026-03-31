#!/usr/bin/env python3
import inspect
import sys
from typing import Any

from tqdm import tqdm
import json
import os
import uuid
import fire

from .recall_metrics import evaluate, evaluate_student_search_results
from .indexer import index_files, retrieve_chunks
from .exceptions import LLMException, LogType, log_message
from .data_models import (
    MinimalSource,
    StudentSearchResults,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResultsAndAnswer,
    MinimalAnswer,
)
from .ai import AI


def validate_args(cli_map: dict[str, Any]) -> None:
    argv = sys.argv[1:]

    if not argv:
        return

    command = argv[0]
    if command not in cli_map:
        return
    func = cli_map[command]

    sig = inspect.signature(func)
    valid_params = set(sig.parameters.keys())

    passed_flags = {
        arg.split("=")[0].lstrip("-")
        for arg in argv[1:]
        if arg.startswith("--")
    }

    unknown = passed_flags - valid_params
    if unknown:
        raise LLMException(f"Unknown arguments for '{command}': {unknown}")


class CLI:
    """
    Command Line Interface for the RAG evaluation and indexing tooling.
    """
    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Index the repository files to create a searchable BM25 index.

        Args:
            max_chunk_size (int, optional): The maximum number of characters
            per chunk. Defaults to 2000.
        """
        if not isinstance(max_chunk_size, int):
            raise LLMException("Invalid arguments!")
        if max_chunk_size <= 0 or max_chunk_size > 2000:
            raise LLMException("max_chunk_size field need to be positive and \
lower than 2000")
        index_files("./data/raw/", max_chunk_size)

    def search(self, query: str, k: int = 5) -> None:
        """
        Search for a single query using the pre-built BM25 index.

        Args:
            query (str): The search query string.
            k (int, optional): The number of top documents to retrieve.
            Defaults to 5.
        """
        if not isinstance(query, str) \
                or not isinstance(k, int):
            raise LLMException("Invalid arguments!")
        found_files: list[MinimalSource] = []
        retrieve_chunks(query, found_files, k=k)
        result = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id=str(uuid.uuid4()),
                    question=query,
                    retrieved_sources=found_files,
                )
            ],
            k=k,
        )
        print(result.model_dump_json(indent=2))

    def search_dataset(
        self, dataset_path: str, save_directory: str, k: int = 5
    ) -> None:
        """
        Process multiple questions from a dataset and output the search
        results.

        Args:
            dataset_path (str): Path to the input dataset configuration file.
            save_directory (str): The directory where search results will be
            persisted.
            k (int, optional): The number of search chunks to retain per query.
            Defaults to 5.
        """
        if not isinstance(save_directory, str) \
                or not isinstance(dataset_path, str) or not isinstance(k, int):
            raise LLMException("Invalid arguments!")
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = RagDataset.model_validate(json.load(f))
        except Exception as e:
            raise LLMException(f"failed to read file: {dataset_path}") from e
        search_results = []
        for item in tqdm(dataset.rag_questions, desc="Searching dataset"):
            found_files: list[MinimalSource] = []
            retrieve_chunks(item.question, found_files, k=k)
            search_results.append(
                MinimalSearchResults(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=found_files,
                )
            )

        result = StudentSearchResults(search_results=search_results, k=k)

        os.makedirs(save_directory, exist_ok=True)
        filename = os.path.basename(dataset_path)
        output_file_path = os.path.join(save_directory, filename)
        try:
            with open(output_file_path, "w", encoding="utf-8") as f:
                f.write(result.model_dump_json(indent=2))
        except Exception as e:
            raise LLMException(f"failed to write file: \
{output_file_path}") from e
        log_message(f"Saved student_search_results to {output_file_path}!",
                    LogType.SUCCESS)

    def answer(self, query: str, k: int = 5) -> None:
        """
        Answer a single question directly by generating context through BM25
        and processing via LLM.

        Args:
            query (str): The specific question to be answered by the system.
            k (int, optional): The number of contextual chunks to retrieve.
            Defaults to 5.
        """
        if not isinstance(query, str) \
                or not isinstance(k, int):
            raise LLMException("Invalid arguments!")
        found_files: list[MinimalSource] = []
        retrieve_chunks(query, found_files, k=k)

        model = AI()
        answer_text, t = model.RAG(query, k=k)

        result = StudentSearchResultsAndAnswer(
            search_results=[
                MinimalAnswer(
                    question_id=str(uuid.uuid4()),
                    question=query,
                    retrieved_sources=found_files,
                    answer=answer_text,
                )
            ],
            k=k,
        )
        print(result.model_dump_json(indent=2))
        log_message(f"Answered in {t:.2f}s", LogType.INFO)

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """
        Generate natural language answers derived from pre-calculated student
        search results.

        Args:
            student_search_results_path (str): The file path reading previously
            acquired search results.
            save_directory (str): Path of destination where the finalized
            answers JSON will be dumped.

        Raises:
            LLMException: Could not validate or obtain specified student search
            results wrapper.
        """
        if not isinstance(student_search_results_path, str) \
                or not isinstance(save_directory, str):
            raise LLMException("Invalid arguments!")
        try:
            with open(student_search_results_path, "r", encoding="utf-8") as f:
                search_data = StudentSearchResults.model_validate(json.load(f))
        except Exception as e:
            raise LLMException(f"failed to read file: \
{student_search_results_path}") from e

        model = AI()
        answers = []

        num_questions = len(search_data.search_results)
        log_message(f"Loaded {num_questions} questions from \
{student_search_results_path}", LogType.INFO)

        for result in tqdm(
            search_data.search_results, desc="Generating answers"
        ):
            answer_text, time = model.RAG(result.question, k=search_data.k)
            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer_text,
                )
            )

        final_result = StudentSearchResultsAndAnswer(
            search_results=answers, k=search_data.k
        )

        os.makedirs(save_directory, exist_ok=True)
        filename = os.path.basename(student_search_results_path)
        output_file_path = os.path.join(save_directory, filename)
        try:
            with open(output_file_path, "w", encoding="utf-8") as f:
                f.write(final_result.model_dump_json(indent=2))
        except Exception as e:
            raise LLMException(f"failed to write file: \
{output_file_path}") from e
        log_message(f"Saved student_search_results_and_answer \
to {output_file_path}!", LogType.SUCCESS)

    def evaluate(
        self,
        student_answer_path: str | None = None,
        dataset_path: str | None = None,
        k: int = 10
    ) -> None:
        """
        Evaluate student search answers locally and verify ground truth
        correctness across results.

        Args:
            student_answer_path (str | None, optional): Path where local
            dataset answers reside.
            dataset_path (str | None, optional): Path correlating answer
            references.
            k (int, optional): Retrieval evaluation recall threshold.
            Defaults to 10.
        """
        if not (isinstance(student_answer_path, str)
                or isinstance(student_answer_path, type(None))) \
                or not (isinstance(dataset_path, str)
                        or isinstance(dataset_path,
                                      type(None))) or not isinstance(k, int):
            raise LLMException("Invalid arguments!")
        if student_answer_path and dataset_path:
            evaluate_student_search_results(
                student_answer_path, dataset_path, k
            )
        else:
            evaluate("docs", 5)
            evaluate("code", 5)


def main() -> None:
    """
    Main execution routine for the CLI wrapper interface.
    """
    cli = CLI()
    commands = {
        "index": cli.index,
        "search": cli.search,
        "search_dataset": cli.search_dataset,
        "answer": cli.answer,
        "answer_dataset": cli.answer_dataset,
        "evaluate": cli.evaluate,
    }
    validate_args(commands)
    fire.Fire(commands)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        log_message("Stopped the program.", LogType.WARNING)
        pass
    except LLMException as e:
        e.pretty_print()
    except FileNotFoundError as e:
        log_message(f"Could not access file: {e}", LogType.ERROR)
    except Exception as e:
        log_message(f"An error occurred: {e}", LogType.ERROR)
