"""
Base interface for embedding providers.

Defines the common interface that all embedding providers must implement.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
from langchain_core.embeddings import Embeddings


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def get_embeddings(self) -> Embeddings:
        """
        Return the LangChain embeddings instance.
        
        Returns:
            Embeddings instance configured for this provider
        """
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """
        Return the provider name for logging and identification.
        
        Returns:
            Human-readable provider name (e.g., "OpenAI", "Azure OpenAI")
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """
        Return the model name being used.
        
        Returns:
            Model identifier (e.g., "text-embedding-3-small")
        """
        pass
    
    @abstractmethod
    def get_provider_info(self) -> Dict[str, Any]:
        """
        Return comprehensive provider information for logging and debugging.
        
        Returns:
            Dictionary containing provider type, model, endpoint, and other config
        """
        pass
