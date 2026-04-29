"""
Pydantic v2 models for parsed_v2 chunk output and related structures.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChunkRole(str, Enum):
    PARENT = "parent"
    CHILD = "child"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"


class ChunkType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"


class HierarchyInfo(BaseModel):
    document_id: str = ""
    document_name: str = ""
    volume: int = 1
    part: str = "Unknown"
    section: str = "Unknown"
    clause_number: str = "0.0"
    clause_title: str = ""
    depth: int = 0


class BoundingBox(BaseModel):
    l: float = 0.0
    t: float = 0.0
    r: float = 0.0
    b: float = 0.0


class LocationInfo(BaseModel):
    page_number: int = 0
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    bbox: Optional[BoundingBox] = None


class CrossReference(BaseModel):
    ref_type: str = "clause"
    ref_text: str = ""
    target_clause_id: Optional[str] = None
    target_chunk_id: Optional[str] = None
    resolved: bool = False


class TableData(BaseModel):
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    merge_map: Dict[str, Any] = Field(default_factory=dict)
    markdown: str = ""
    json_rows: List[Dict[str, Any]] = Field(default_factory=list)
    caption: str = ""
    table_number: Optional[str] = None
    confidence: float = 0.0
    extraction_method: str = "docling"


class FigureData(BaseModel):
    image_path: Optional[str] = None
    caption: str = ""
    figure_number: Optional[str] = None
    vlm_description: Optional[str] = None
    dpi: Optional[float] = None


class FormulaData(BaseModel):
    latex: str = ""
    raw_text: str = ""
    equation_number: Optional[str] = None
    variable_definitions: Dict[str, str] = Field(default_factory=dict)
    extraction_method: str = "regex"


class QualityMetrics(BaseModel):
    text_confidence: float = 1.0
    extraction_method: str = "docling"
    validation_flags: Dict[str, bool] = Field(default_factory=dict)


class ChunkDocument(BaseModel):
    """Unified chunk written to parsed_v2/.../chunks/<id>.json"""

    chunk_id: str
    chunk_type: ChunkType = ChunkType.TEXT
    role: ChunkRole = ChunkRole.CHILD
    parent_chunk_id: Optional[str] = None
    text: str = ""
    hierarchy: HierarchyInfo = Field(default_factory=HierarchyInfo)
    location: LocationInfo = Field(default_factory=LocationInfo)
    table: Optional[TableData] = None
    figure: Optional[FigureData] = None
    formula: Optional[FormulaData] = None
    cross_references: List[CrossReference] = Field(default_factory=list)
    quality: QualityMetrics = Field(default_factory=QualityMetrics)
    has_footnote: bool = False
    footnote_text: Optional[str] = None
    token_estimate: int = 0
    extra: Dict[str, Any] = Field(default_factory=dict)

    def estimate_tokens(self) -> int:
        if self.token_estimate:
            return int(self.token_estimate)
        if not self.text:
            return 0
        return max(1, len(self.text) // 4)
