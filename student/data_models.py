from typing import List
import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """
    Representation of a single chunk source snippet. It includes the file path
    along with character limits.
    """
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """
    Holds an unsolved RAG query without ground truth chunks or answer format.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """
    Represents a solved, valid expected output struct containing the right
    answer.
    """
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """
    Top-level wrapper mapping raw dataset data to RAG specific structures.
    """
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """
    Response model representation that stores purely search engine chunk
    retrieval output.
    """
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """
    Similar to a MinimalSearchResults data object, but includes an actual
    inferred text response.
    """
    answer: str


class StudentSearchResults(BaseModel):
    """
    Structure representing list of minimal-results processed from student's
    search routine.
    """
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """
    Structure summarizing the RAG overall queries answer response data
    generated locally.
    """
    search_results: List[MinimalAnswer]
    k: int
