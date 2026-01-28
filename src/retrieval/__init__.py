"""
Retrieval Module - Vector Store and Query Routing

Classes:
    VectorStoreManager: ChromaDB vector store operations
    QueryRouter: Analyzes queries and applies metadata filters
"""
# Lazy imports to avoid circular dependencies
# Use: from src.retrieval.store import VectorStoreManager
# Use: from src.retrieval.router import QueryRouter

__all__ = ['VectorStoreManager', 'QueryRouter']
