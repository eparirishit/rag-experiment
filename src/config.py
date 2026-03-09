"""
Configuration settings for Inclusion Agent System.
Supports OpenAI and Azure OpenAI providers with credentials from environment or keyring.
"""
from pydantic_settings import BaseSettings
from pathlib import Path
import os
from dotenv import load_dotenv

# Load .env file at module import time
load_dotenv()


def get_openai_api_key() -> str:
    """Get OpenAI API key from environment or keyring."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key
    
    try:
        import keyring
        api_key = keyring.get_password("openai", "api_key")
        if api_key:
            return api_key
    except Exception:
        pass
    
    raise ValueError(
        "OPENAI_API_KEY not found. Set it via:\n"
        "  export OPENAI_API_KEY=sk-...\n"
        "  or in .env file"
    )


def setup_langsmith():
    """
    Configure LangSmith for observability.
    
    Set these environment variables:
        LANGSMITH_API_KEY=lsv2_...
        LANGSMITH_PROJECT=inclusion-agent (optional)
    """
    api_key = os.getenv("LANGSMITH_API_KEY")
    
    if api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"
        os.environ["LANGCHAIN_API_KEY"] = api_key
        
        project = os.getenv("LANGSMITH_PROJECT", "inclusion-agent")
        os.environ["LANGCHAIN_PROJECT"] = project
        
        print(f"LangSmith tracing enabled (project: {project})")
        return True
    else:
        print("LangSmith disabled (set LANGSMITH_API_KEY to enable)")
        return False


class Settings(BaseSettings):
    # App Config
    APP_NAME: str = "Inclusion Agent"
    VERSION: str = "1.0.0"
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"
    
    # Embedding Provider Configuration
    EMBEDDING_PROVIDER: str = "openai"  # "openai" or "azure"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # LLM Provider Configuration
    LLM_PROVIDER: str = "openai"  # "openai" or "azure"
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"
    LLM_MODEL: str = "gpt-4o"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # Azure OpenAI Configuration
    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_BASE_URL: str = ""
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"
    
    # LLM Config
    LLM_TEMPERATURE: float = 0.2
    ENCODING_NAME: str = "cl100k_base"
    CHUNK_SIZE_LIMIT: int = 3000
    CHUNK_OVERLAP: int = 200
    
    # Ingestion Config
    BATCH_SIZE: int = 500
    BATCH_DELAY: float = 0.5
    
    # Rate Limit Config
    RATE_LIMIT_RETRY_MAX: int = 5
    RATE_LIMIT_BASE_DELAY: int = 60
    
    # Retrieval Config
    RETRIEVAL_K: int = 10
    VECTOR_WEIGHT: float = 0.6
    KEYWORD_WEIGHT: float = 0.4
    
    # Chat Config
    MAX_CHAT_HISTORY: int = 20
    
    # LangSmith Configuration (optional)
    LANGSMITH_PROJECT: str = "inclusion-agent"
    
    # Column Mapping for Excel files
    COLUMN_MAPPING: dict = {
        "project_id": "Project_ID",
        "project_name": "Project Name",
        "subcontractor": "Subcontractor",
        "scope_title": "Scope Title",
        "description": "Description Clean",
        "inclusions": "Inclusions",
        "exclusions": "Exclusions",
    }

    @property
    def COLLECTION_NAME(self) -> str:
        """Generate collection name based on embedding provider."""
        return f"construction_rag_{self.EMBEDDING_PROVIDER}"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()