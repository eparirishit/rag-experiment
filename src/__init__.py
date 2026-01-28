"""
A Retrieval-Augmented Generation system for construction project documentation.

Modules:
    ingestion: Excel data loading and text chunking
    retrieval: Vector store and query routing
    generation: LLM chain and prompt templates
"""
# Config is safe to import eagerly
from src.config import settings

__all__ = ['settings']
