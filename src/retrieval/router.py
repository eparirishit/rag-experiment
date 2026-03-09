"""
Query Router for Construction RAG System.

Analyzes user queries to determine if metadata filters should be applied
before vector search (e.g., filtering by project_id or subcontractor name).
"""
from typing import Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, AzureChatOpenAI
from src.config import settings
from src.retrieval.store import VectorStoreManager
from src.generation.prompts import FILTER_EXTRACTION_PROMPT
from src.logging_config import get_logger
from src.embeddings.credentials import CredentialManager
from src.embeddings.providers import normalize_azure_endpoint

logger = get_logger(__name__)


class SearchFilters(BaseModel):
    """
    Pydantic model for query filter extraction.
    
    Used with LLM tool calling to extract metadata filters from user queries.
    Only extracts filters when user explicitly mentions specific entities.
    """
    project_id: Optional[str] = Field(
        None, 
        description="Extract ONLY if the user explicitly mentions a specific project ID number (e.g., '1183981', 'project 984673'). "
                    "Do NOT extract if the user is asking ABOUT projects in general."
    )
    project_name: Optional[str] = Field(
        None,
        description="Extract ONLY if the user explicitly mentions a specific project NAME (e.g., 'Chelsea-TCC', 'Brightview Eatontown'). "
                    "This is the human-readable project name, not the numeric ID."
    )
    subcontractor: Optional[str] = Field(
        None, 
        description="Extract ONLY if the user explicitly mentions a specific company/contractor NAME (e.g., 'ABC Corp', 'Atlantic Aluminum'). "
                    "Do NOT extract generic terms like 'metal railings', 'plumbing', 'HVAC' - these are NOT subcontractor names. "
                    "Do NOT extract if the user is asking WHO or WHICH subcontractor handles something."
    )
    commitment_id: Optional[str] = Field(
        None,
        description="Extract ONLY if the user explicitly mentions a commitment ID number (e.g., 'commitment 7699264')."
    )
    scope_title: Optional[str] = Field(
        None,
        description="Extract ONLY if the user explicitly mentions a specific scope/work title (e.g., 'Aluminum Railings', 'HVAC Systems', 'Electrical Work'). "
                    "This filters to a specific type of work/scope."
    )


class QueryRouter:
    def __init__(self, vector_manager=None):
        """
        Initialize QueryRouter with optional VectorStoreManager dependency.
        
        Args:
            vector_manager: Optional VectorStoreManager instance. If None, creates new one.
        """
        if settings.LLM_PROVIDER == "azure":
            cred_manager = CredentialManager()
            creds = cred_manager.get_azure_credentials()
            base_url = normalize_azure_endpoint(creds["base_url"])
            
            self.llm = AzureChatOpenAI(
                azure_deployment=settings.LLM_MODEL,
                azure_endpoint=base_url,
                api_key=creds["api_key"],
                api_version=creds.get("api_version", settings.AZURE_OPENAI_API_VERSION),
                temperature=0
            )
            logger.info(f"QueryRouter initialized with Azure OpenAI: {settings.LLM_MODEL}")
        else:
            cred_manager = CredentialManager()
            api_key = cred_manager.get_openai_api_key()
            
            self.llm = ChatOpenAI(
                model=settings.LLM_MODEL,
                openai_api_key=api_key,
                temperature=0
            )
            logger.info(f"QueryRouter initialized with OpenAI: {settings.LLM_MODEL}")
        
        self.filter_chain = FILTER_EXTRACTION_PROMPT | self.llm.bind_tools([SearchFilters])
        self.vector_manager = vector_manager or VectorStoreManager()
        logger.info("QueryRouter initialization complete")

    def get_filters_for_query(self, query: str) -> dict:
        """
        Analyzes query and returns filter dict (for use with scored search).
        
        Args:
            query: The user query to analyze
            
        Returns:
            Dict of filters or empty dict if no filters detected
        """
        logger.info(f"Extracting filters for query: '{query}'")
        
        try:
            response = self.filter_chain.invoke({"query": query})
            logger.debug(f"Filter extraction response: {response.tool_calls}")
        except Exception as e:
            logger.error(f"Error extracting filters: {str(e)}", exc_info=True)
            return {}
        
        filters = {}
        
        if response.tool_calls:
            args = response.tool_calls[0]['args']
            
            filter_fields = [
                ('project_id', 'project_id'),
                ('project_name', 'project_name'),
                ('subcontractor', 'subcontractor'),
                ('commitment_id', 'commitment_id'),
                ('scope_title', 'scope_title'),
            ]
            
            for arg_name, filter_key in filter_fields:
                if args.get(arg_name):
                    filters[filter_key] = str(args[arg_name])
                    logger.info(f"Filter extracted: {filter_key} = {args[arg_name]}")
        
        if not filters:
            logger.info("No filters extracted - using semantic search only")
        
        return filters
