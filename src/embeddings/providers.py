"""
Concrete embedding provider implementations.

Provides OpenAI and Azure OpenAI embedding providers.
"""
import re
from typing import Dict, Any
from langchain_openai import OpenAIEmbeddings, AzureOpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from src.embeddings.base import BaseEmbeddingProvider
from src.embeddings.credentials import CredentialManager
from src.logging_config import get_logger
from openai import OpenAIError, AuthenticationError, PermissionDeniedError, NotFoundError

logger = get_logger(__name__)


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider."""
    
    def __init__(self, model: str, credential_manager: CredentialManager):
        self.model = model
        self.credential_manager = credential_manager
        self._embeddings = None
        logger.info(f"OpenAI provider initialized with model: {model}")
    
    def get_embeddings(self) -> Embeddings:
        """Return configured OpenAI embeddings instance."""
        if self._embeddings is None:
            try:
                api_key = self.credential_manager.get_openai_api_key()
                self._embeddings = OpenAIEmbeddings(
                    model=self.model,
                    openai_api_key=api_key
                )
                logger.info(f"OpenAI embeddings created: {self.model}")
            except ValueError as e:
                logger.error(f"Credential error: {e}")
                raise ValueError(f"OpenAI credentials not configured: {e}")
            except AuthenticationError as e:
                logger.error(f"Authentication failed: {e}")
                raise ValueError(
                    "OpenAI authentication failed. Please verify your API key is correct."
                )
            except Exception as e:
                logger.error(f"Error creating OpenAI embeddings: {e}", exc_info=True)
                raise ValueError(f"Failed to initialize OpenAI embeddings: {e}")
        return self._embeddings
    
    def get_provider_name(self) -> str:
        return "OpenAI"
    
    def get_model_name(self) -> str:
        return self.model
    
    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "type": "OpenAI",
            "model": self.model,
            "provider": self.get_provider_name()
        }


class AzureOpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """Azure OpenAI embedding provider."""
    
    def __init__(self, model: str, credential_manager: CredentialManager):
        self.model = model
        self.credential_manager = credential_manager
        self._embeddings = None
        logger.info(f"Azure OpenAI provider initialized with model: {model}")
    
    def get_embeddings(self) -> Embeddings:
        """Return configured Azure OpenAI embeddings instance."""
        if self._embeddings is None:
            try:
                creds = self.credential_manager.get_azure_credentials()
                
                base_url = normalize_azure_endpoint(creds["base_url"])
                
                self._base_url = base_url
                self._api_version = creds.get("api_version", "2024-02-01")
                
                self._embeddings = AzureOpenAIEmbeddings(
                    azure_deployment=self.model,
                    azure_endpoint=base_url,
                    api_key=creds["api_key"],
                    api_version=self._api_version,
                    dimensions=1536,
                )
                logger.info(f"Azure OpenAI embeddings created: {self.model}")
                logger.debug(f"Normalized Base URL: {base_url}, API version: {self._api_version}")
            except ValueError as e:
                logger.error(f"Credential error: {e}")
                raise ValueError(f"Azure OpenAI credentials not configured: {e}")
            except NotFoundError as e:
                logger.error(f"Azure endpoint not found (404): {e}")
                raise ValueError(
                    "Azure OpenAI endpoint not found (404). Please check your "
                    f"AZURE_OPENAI_BASE_URL configuration.\nCurrent URL: {creds.get('base_url', 'Not set')}"
                )
            except PermissionDeniedError as e:
                logger.error(f"Permission denied (403): {e}")
                raise ValueError(
                    "Access denied to Azure OpenAI resource (403).\n"
                    "This may be due to network restrictions (VNet). Please:\n"
                    "  - Connect to your organization's VPN\n"
                    "  - Verify the endpoint URL is correct\n"
                    "  - Check Azure resource networking settings"
                )
            except AuthenticationError as e:
                logger.error(f"Authentication failed (401): {e}")
                raise ValueError(
                    "Azure OpenAI authentication failed (401). Please verify your API key."
                )
            except Exception as e:
                logger.error(f"Error creating Azure OpenAI embeddings: {e}", exc_info=True)
                raise ValueError(f"Failed to initialize Azure OpenAI embeddings: {e}")
        return self._embeddings
    
    def get_provider_name(self) -> str:
        return "Azure OpenAI"
    
    def get_model_name(self) -> str:
        return self.model
    
    def get_provider_info(self) -> Dict[str, Any]:
        info = {
            "type": "Azure OpenAI",
            "model": self.model,
            "provider": self.get_provider_name()
        }
        if hasattr(self, '_base_url'):
            info["base_url"] = self._base_url
        if hasattr(self, '_api_version'):
            info["api_version"] = self._api_version
        return info


def normalize_azure_endpoint(url: str) -> str:
    """
    Normalize Azure OpenAI endpoint URL.
    
    The Azure SDK automatically appends '/openai/...' paths, so we need to
    strip them if they're already in the URL to avoid double paths.
    """
    url = url.rstrip('/')
    
    patterns = [
        r'/openai/.*$',
        r'/v1/?$',
    ]
    
    original_url = url
    for pattern in patterns:
        url = re.sub(pattern, '', url, flags=re.IGNORECASE)
    
    url = url.rstrip('/') + '/'
    
    if original_url != url.rstrip('/'):
        logger.info(f"Normalized Azure endpoint URL:")
        logger.info(f"  Original: {original_url}")
        logger.info(f"  Normalized: {url}")
    
    return url
