"""
Credential manager for secure API key storage.

Supports keyring for secure storage with fallback to environment variables.
"""
import os
import keyring
from typing import Dict, Optional
from src.logging_config import get_logger

logger = get_logger(__name__)


def _get_secret(service: str, user: str) -> str | None:
    """
    Get a secret from keyring with fallback to environment variable.
    
    Args:
        service: Service name for keyring
        user: Username/key name for keyring, also used as env var name
        
    Returns:
        Secret value or None if not found
    """
    try:
        val = keyring.get_password(service, user)
        if val:
            return val
    except Exception:
        pass
    return os.getenv(user)


class CredentialManager:
    """Manages credentials with keyring (secure) and .env fallback."""
    
    SERVICE_NAME = "imc_dev01"
    
    def get_openai_api_key(self) -> str:
        """
        Get OpenAI API key from keyring or .env.
        
        Returns:
            OpenAI API key
            
        Raises:
            ValueError: If API key not found in keyring or environment
        """
        api_key = _get_secret(self.SERVICE_NAME, "OPENAI_API_KEY")
        
        if api_key:
            logger.info("OpenAI API key retrieved")
            return api_key
        
        raise ValueError("OpenAI API key not found in keyring or .env. Set OPENAI_API_KEY environment variable.")
    
    def get_azure_credentials(self) -> Dict[str, str]:
        """
        Get Azure OpenAI credentials from keyring or .env.
        
        Returns:
            Dictionary with 'api_key', 'base_url', and 'api_version'
            
        Raises:
            ValueError: If required credentials not found
        """
        api_key = _get_secret(self.SERVICE_NAME, "AZURE_OPENAI_API_KEY")
        base_url = _get_secret(self.SERVICE_NAME, "AZURE_OPENAI_BASE_URL")
        api_version = _get_secret(self.SERVICE_NAME, "AZURE_OPENAI_API_VERSION") or "2024-02-01"
        
        if not api_key or not base_url:
            raise ValueError(
                "Azure OpenAI credentials not found. Set AZURE_OPENAI_API_KEY and "
                "AZURE_OPENAI_BASE_URL environment variables, or store in keyring."
            )
        
        logger.info("Azure OpenAI credentials retrieved")
        return {
            "api_key": api_key,
            "base_url": base_url,
            "api_version": api_version
        }
    
    def set_openai_api_key(self, api_key: str) -> None:
        """Store OpenAI API key in keyring."""
        try:
            keyring.set_password(self.SERVICE_NAME, "OPENAI_API_KEY", api_key)
            logger.info("OpenAI API key stored in keyring")
        except Exception as e:
            logger.error(f"Failed to store OpenAI API key in keyring: {e}")
            raise
    
    def set_azure_credentials(
        self, 
        api_key: str, 
        base_url: str, 
        api_version: str = "2024-02-01"
    ) -> None:
        """Store Azure OpenAI credentials in keyring."""
        try:
            keyring.set_password(self.SERVICE_NAME, "AZURE_OPENAI_API_KEY", api_key)
            keyring.set_password(self.SERVICE_NAME, "AZURE_OPENAI_BASE_URL", base_url)
            keyring.set_password(self.SERVICE_NAME, "AZURE_OPENAI_API_VERSION", api_version)
            logger.info("Azure OpenAI credentials stored in keyring")
        except Exception as e:
            logger.error(f"Failed to store Azure OpenAI credentials in keyring: {e}")
            raise
    
    def clear_openai_credentials(self) -> None:
        """Clear OpenAI credentials from keyring."""
        try:
            keyring.delete_password(self.SERVICE_NAME, "OPENAI_API_KEY")
            logger.info("OpenAI credentials cleared from keyring")
        except keyring.errors.PasswordDeleteError:
            logger.debug("No OpenAI credentials found in keyring to clear")
    
    def clear_azure_credentials(self) -> None:
        """Clear Azure OpenAI credentials from keyring."""
        try:
            keyring.delete_password(self.SERVICE_NAME, "AZURE_OPENAI_API_KEY")
            keyring.delete_password(self.SERVICE_NAME, "AZURE_OPENAI_BASE_URL")
            keyring.delete_password(self.SERVICE_NAME, "AZURE_OPENAI_API_VERSION")
            logger.info("Azure OpenAI credentials cleared from keyring")
        except keyring.errors.PasswordDeleteError:
            logger.debug("No Azure OpenAI credentials found in keyring to clear")
