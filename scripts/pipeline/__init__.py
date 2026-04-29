"""
Hybrid PDF parsing pipeline v2 (Docling + table/image/formula + chunking + Neo4j-ready JSON).
"""

from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.schema import (
    BoundingBox,
    ChunkDocument,
    ChunkRole,
    ChunkType,
    CrossReference,
    FigureData,
    FormulaData,
    HierarchyInfo,
    LocationInfo,
    QualityMetrics,
    TableData,
)

__all__ = [
    "PipelineConfig",
    "PipelineOrchestrator",
    "BoundingBox",
    "ChunkDocument",
    "ChunkRole",
    "ChunkType",
    "CrossReference",
    "FigureData",
    "FormulaData",
    "HierarchyInfo",
    "LocationInfo",
    "QualityMetrics",
    "TableData",
]


def __getattr__(name: str):
    if name == "PipelineOrchestrator":
        from scripts.pipeline.orchestrator import PipelineOrchestrator

        return PipelineOrchestrator
    raise AttributeError(name)
