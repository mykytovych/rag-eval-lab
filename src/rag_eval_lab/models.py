"""Data shared between ingestion, retrieval and evaluation."""

from pydantic import BaseModel, ConfigDict


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str  # "<doc_id>:<n>", unique within one index
    doc_id: str  # page path relative to docs/en/docs, e.g. "tutorial/body.md"
    anchors: tuple[str, ...]  # heading anchors of the sections the chunk covers
    text: str


class ScoredChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float  # comparable only within one retriever's results
