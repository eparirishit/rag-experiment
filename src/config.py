"""
Configuration settings for Construction RAG System.
"""
from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # App Config
    APP_NAME: str = "Construction AI Assistant"
    VERSION: str = "1.0.0"
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"
    COLLECTION_NAME: str = "construction_rag"
    
    # OpenAI Configuration
    OPENAI_API_KEY: str
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4o"
    
    # Model Settings
    ENCODING_NAME: str = "cl100k_base"
    CHUNK_SIZE_LIMIT: int = 3000
    CHUNK_OVERLAP: int = 200
    
    # Ingestion Config
    BATCH_SIZE: int = 500
    
    # Retrieval Config
    RETRIEVAL_K: int = 10
    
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

    class Config:
        env_file = ".env"

settings = Settings()