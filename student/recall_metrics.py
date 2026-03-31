import json

from .indexer import retrieve_chunks
from .data_models import AnsweredQuestion, MinimalSource
from .exceptions import LLMException, LogType, log_message
from tqdm import tqdm


def evaluate(type: str, k: int = 3) -> None:
    """
    Evaluates chunk generation logic on the public code/docs datasets.

    Args:
        type (str): Type of retrieval expected to be parsed. Valid values:
        "code", "docs".
        k (int, optional): Cutoff threshold for retrieved chunks count limits.
        Defaults to 3.

    Raises:
        LLMException: Raises context verification failure if mode value not
        "code" or "docs".
    """
    if type not in ["code", "docs"]:
        raise LLMException("Invalid evaluate mode, only code or docs allowed")
    with open(
        f"./data/datasets/public/AnsweredQuestions/dataset_{type}_public.json",
        "r",
    ) as f:
        data = json.load(f)
        question_list = [
            AnsweredQuestion(**d) for d in data.get("rag_questions", [])
        ]

        recalls = []
        for question in tqdm(question_list, desc=f"Evaluating {type}"):
            found_files: list[MinimalSource] = []
            retrieve_chunks(question.question, found_files, k=k)

            hits = 0
            total_relevant = len(question.sources)
            for source in question.sources:
                gt_path = (
                    source.file_path
                    if source.file_path.startswith("./")
                    else f"./{source.file_path}"
                )
                gt_start = source.first_character_index
                gt_end = source.last_character_index

                for found in found_files:
                    pred_path = found.file_path
                    pred_start = found.first_character_index
                    pred_end = found.last_character_index

                    if pred_path != gt_path:
                        continue

                    overlap = max(
                        0, min(gt_end, pred_end) - max(gt_start, pred_start)
                    )
                    gt_length = gt_end - gt_start

                    if gt_length <= 0 or overlap / gt_length >= 0.05:
                        hits += 1
                        break

            recall = hits / total_relevant if total_relevant > 0 else 0
            recalls.append(recall)

        final_recall = sum(recalls) * 100 / len(recalls) if recalls else 0

        log_message(
            f"""RAG evaluation:
Recall@{k} ({type}) = {final_recall:.2f}%""",
            LogType.INFO,
        )

    # validate data
    if (type == "code" and final_recall < 45.0) or (
        type == "docs" and final_recall < 55.0
    ):
        log_message(
            f"Recall@{k} for {type} has not been achieved!", LogType.WARNING
        )


def evaluate_student_search_results(student_answer_path: str,
                                    dataset_path: str, k: int) -> None:
    """
    Measures search overlap logic by parsing results mapping file and
    correlating answers.

    Args:
        student_answer_path (str): Specific file mapping student result schema
        logic.
        dataset_path (str): Benchmark references containing expected source
        references.
        k (int): Threshold cutoff limit for evaluation metric.

    Raises:
        LLMException: Raises error context if the generated local answers lack
        valid structure dict formats.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        dataset_questions = {
            d["question_id"]: AnsweredQuestion(**d)
            for d in data.get("rag_questions", [])
            if "sources" in d
        }

    with open(student_answer_path, "r", encoding="utf-8") as f:
        student_data = json.load(f)
        if "search_results" not in student_data:
            raise LLMException("Invalid student answers format")
        search_results = student_data["search_results"]
    recalls = []
    for result in search_results:
        question_id = result.get("question_id")
        if question_id not in dataset_questions:
            continue

        gt_question = dataset_questions[question_id]

        found_files = [
            MinimalSource(**source)
            for source in result.get("retrieved_sources", [])[:k]
        ]

        hits = 0
        total_relevant = len(gt_question.sources)
        for source in gt_question.sources:
            gt_path = (
                source.file_path
                if source.file_path.startswith("./")
                else f"./{source.file_path}"
            )
            gt_start = source.first_character_index
            gt_end = source.last_character_index

            for found in found_files:
                pred_path = found.file_path
                pred_start = found.first_character_index
                pred_end = found.last_character_index

                if pred_path != gt_path:
                    continue

                overlap = max(
                    0, min(gt_end, pred_end) - max(gt_start, pred_start)
                )
                gt_length = gt_end - gt_start

                if gt_length <= 0 or overlap / gt_length >= 0.05:
                    hits += 1
                    break

        recall = hits / total_relevant if total_relevant > 0 else 0
        recalls.append(recall)

    final_recall = sum(recalls) * 100 / len(recalls) if recalls else 0

    log_message(
        f"""RAG evaluation:
Recall@{k} = {final_recall:.2f}%""",
        LogType.INFO,
    )
