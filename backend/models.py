"""
Pydantic v2 request, response, and Gemini structured-output schemas for DocFlow AI.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Document Models
# ---------------------------------------------------------------------------

class DocumentOut(BaseModel):
    id: str
    filename: str
    file_size_kb: float
    total_pages: int
    chunk_count: int
    status: str
    error_message: Optional[str] = None
    has_extraction: bool = False
    created_at: Optional[str] = None


class UploadResponse(BaseModel):
    document: DocumentOut
    processing_time_ms: int
    message: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentOut]
    total_documents: int
    total_chunks: int
    db_backend: str = "sqlite"


class DeleteDocumentResponse(BaseModel):
    deleted_id: str
    filename: str
    removed_chunks: int
    remaining_vectors: int
    message: str


class PageInspectResponse(BaseModel):
    doc_id: str
    filename: str
    page_number: int
    total_pages: int
    text: str
    word_count: int
    char_count: int
    chunk_count_on_page: int


# ---------------------------------------------------------------------------
# RAG Chat & Citation Models
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    doc_id: Optional[str] = Field(
        default=None,
        description="Document UUID to query, or null/'all'/'__all__' to search all uploaded documents.",
    )
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)


class CitationOut(BaseModel):
    citation_id: int
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    id: Optional[int] = None
    doc_id: str
    scope_label: str
    question: str
    answer: str
    citations: List[CitationOut]
    latency_ms: int
    engine_mode: str = "gemini"
    created_at: Optional[str] = None


class ChatHistoryItem(BaseModel):
    id: int
    doc_id: str
    scope_label: str
    question: str
    answer: str
    citations: List[CitationOut]
    latency_ms: int
    created_at: Optional[str] = None


class ChatHistoryResponse(BaseModel):
    doc_id: str
    messages: List[ChatHistoryItem]


# ---------------------------------------------------------------------------
# Structured Extraction Models (also passed directly to Gemini response_schema)
# ---------------------------------------------------------------------------

class KeyDateItem(BaseModel):
    date: str = Field(description="Date or date range exactly as mentioned in the document.")
    event: str = Field(description="Concise description of the event, milestone, or deadline.")
    page: int = Field(default=1, description="Exact 1-based page number where this date appears.")


class KeyEntityItem(BaseModel):
    name: str = Field(description="Name of the person, company, agency, or organization.")
    role_or_type: str = Field(description="Role, title, or entity category (e.g., Vendor, CEO, Client, Regulator).")
    organization: str = Field(default="", description="Associated organization if applicable; empty string if none.")
    page: int = Field(default=1, description="Exact 1-based page number where this entity is referenced.")


class FinancialFigureItem(BaseModel):
    label: str = Field(description="What this amount represents (e.g., Total Contract Value, Q4 Revenue, Penalty Fee).")
    amount: str = Field(description="Numeric value or formatted figure exactly as stated in the document.")
    currency: str = Field(default="Unspecified", description="Currency code or symbol (e.g., USD, INR, EUR, %) if stated.")
    context: str = Field(default="", description="Short clarifying context or period.")
    page: int = Field(default=1, description="Exact 1-based page number where this figure appears.")


class ActionItem(BaseModel):
    task: str = Field(description="Concrete action item, obligation, or recommendation from the document.")
    owner: str = Field(default="Unassigned", description="Responsible person, team, or party if stated.")
    deadline: str = Field(default="Unspecified", description="Target date or timeframe if stated.")
    priority: str = Field(default="Medium", description="Estimated priority: High, Medium, or Low.")
    page: int = Field(default=1, description="Exact 1-based page number supporting this action item.")


class StructuredExtraction(BaseModel):
    document_title: str = Field(description="Official or inferred title of the document.")
    document_type: str = Field(
        description="Category such as Contract, Invoice, Financial Report, Research Paper, Policy, Resume, or Technical Spec."
    )
    executive_summary: str = Field(
        description="Clear 3-5 sentence executive summary grounded strictly in the document content."
    )
    key_dates: List[KeyDateItem] = Field(default_factory=list)
    key_entities: List[KeyEntityItem] = Field(default_factory=list)
    financial_figures: List[FinancialFigureItem] = Field(default_factory=list)
    action_items: List[ActionItem] = Field(default_factory=list)


class ExtractionResponse(BaseModel):
    doc_id: str
    filename: str
    data: StructuredExtraction
    latency_ms: int
    engine_mode: str = "gemini"
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


# ---------------------------------------------------------------------------
# Evaluation & Analytics Models
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500)
    expected_keyword: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=6, ge=1, le=20)


class FaithfulnessJudge(BaseModel):
    is_faithful: bool = Field(
        description="True if every factual claim in the answer is strictly supported by the context excerpts."
    )
    score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(description="Concise 1-2 sentence explanation.")


class EvaluationResultOut(BaseModel):
    id: int
    doc_id: str
    filename: Optional[str] = None
    question: str
    expected_keyword: str
    generated_answer: str
    retrieval_hit: bool
    retrieval_score: float
    keyword_match: bool
    faithfulness_pass: bool
    faithfulness_score: float
    faithfulness_reason: str
    cited_pages: List[int]
    latency_ms: int
    engine_mode: str = "gemini"
    created_at: Optional[str] = None


class AnalyticsResponse(BaseModel):
    db_backend: str = "sqlite"
    total_documents: int
    total_chunks: int
    total_pages: int
    total_queries: int
    avg_latency_ms: float
    total_extractions: int
    total_evaluations: int
    retrieval_hit_rate: float
    keyword_match_rate: float
    faithfulness_pass_rate: float
    document_breakdown: List[Dict[str, Any]]
    recent_queries: List[Dict[str, Any]]
    recent_evaluations: List[Dict[str, Any]]
    latency_series: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# System Settings & Health Models
# ---------------------------------------------------------------------------

class GeminiKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=12, max_length=256)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    mysql: Dict[str, Any]
    gemini: Dict[str, Any]
    vector_store: Dict[str, Any]
