"""
Embedding provider package for RAG system.

Supports multiple embedding providers with easy switching:
- OpenAI
- Azure OpenAI
"""

from src.embeddings.factory import EmbeddingProviderFactory
from src.embeddings.base import BaseEmbeddingProvider

__all__ = ["EmbeddingProviderFactory", "BaseEmbeddingProvider"]
