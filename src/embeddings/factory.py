"""
Factory for creating embedding providers.

Centralizes provider creation logic with support for multiple backends.
"""
from src.embeddings.base import BaseEmbeddingProvider
from src.embeddings.providers import OpenAIEmbeddingProvider, AzureOpenAIEmbeddingProvider
from src.embeddings.credentials import CredentialManager
from src.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingProviderFactory:
    """Factory for creating embedding providers based on configuration."""
    
    SUPPORTED_PROVIDERS = ["openai", "azure"]
    
    @staticmethod
    def create_provider(provider_type: str, model: str) -> BaseEmbeddingProvider:
        """
        Create an embedding provider based on type.
        
        Args:
            provider_type: Type of provider ("openai" or "azure")
            model: Model name/deployment name
            
        Returns:
            Configured embedding provider instance
            
        Raises:
            ValueError: If provider type is not supported
        """
        provider_type_lower = provider_type.lower()
        
        if provider_type_lower not in EmbeddingProviderFactory.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported embedding provider: '{provider_type}'. "
                f"Supported providers: {', '.join(EmbeddingProviderFactory.SUPPORTED_PROVIDERS)}"
            )
        
        credential_manager = CredentialManager()
        
        if provider_type_lower == "openai":
            logger.info(f"Creating OpenAI embedding provider with model: {model}")
            return OpenAIEmbeddingProvider(model, credential_manager)
        elif provider_type_lower == "azure":
            logger.info(f"Creating Azure OpenAI embedding provider with model: {model}")
            return AzureOpenAIEmbeddingProvider(model, credential_manager)
        else:
            raise ValueError(f"Unsupported embedding provider: {provider_type}")
    
    @staticmethod
    def get_supported_providers():
        """Get list of supported provider types."""
        return EmbeddingProviderFactory.SUPPORTED_PROVIDERS.copy()
