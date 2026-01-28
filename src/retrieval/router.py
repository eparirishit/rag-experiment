"""
Query Router for Construction RAG System.

Analyzes user queries to determine if metadata filters should be applied
before vector search (e.g., filtering by project_id or subcontractor name).
"""
from typing import Optional
import logging
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from src.config import settings
from src.retrieval.store import VectorStoreManager
from src.generation.prompts import FILTER_EXTRACTION_PROMPT
from src.logging_config import get_logger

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
    def __init__(self):
        self.llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0)
        # Chain the prompt with the LLM and tools
        self.filter_chain = FILTER_EXTRACTION_PROMPT | self.llm.bind_tools([SearchFilters])
        self.vector_manager = VectorStoreManager()
        logger.info("QueryRouter initialized")

    def get_retriever_for_query(self, query: str):
        """Analyzes query -> Returns a Retriever with or without filters."""
        logger.info(f"Analyzing query: '{query}'")
        
        # Invoke LLM to find filters
        try:
            response = self.filter_chain.invoke({"query": query})
            logger.debug(f"LLM response: {response}")
            logger.debug(f"Tool calls: {response.tool_calls}")
        except Exception as e:
            logger.error(f"Error extracting filters: {str(e)}", exc_info=True)
            return self.vector_manager.get_retriever(search_kwargs={"k": 5})
        
        filters = {}

        if response.tool_calls:
            args = response.tool_calls[0]['args']
            logger.debug(f"Extracted args: {args}")
            
            if args.get('project_id'):
                filters['project_id'] = str(args['project_id'])
                logger.info(f"Filter detected: Project ID = {args['project_id']}")
            
            if args.get('subcontractor'):
                filters['subcontractor'] = str(args['subcontractor'])
                logger.info(f"Filter detected: Subcontractor = {args['subcontractor']}")
        else:
            logger.info("No filters detected - using standard retrieval")

        # Return configured retriever
        if filters:
            logger.info(f"Creating filtered retriever with: {filters}")
            retriever = self.vector_manager.get_retriever(search_kwargs={"k": 5, "filter": filters})
        else:
            logger.info("Creating standard retriever (no filters)")
            retriever = self.vector_manager.get_retriever(search_kwargs={"k": 5})
        
        # Test retrieval only in DEBUG mode to avoid double retrieval in production
        if logger.isEnabledFor(logging.DEBUG):
            try:
                test_docs = retriever.invoke(query)
                logger.debug(f"[DEBUG] Test retrieval: {len(test_docs)} documents")
                for i, doc in enumerate(test_docs):
                    logger.debug(f"[DEBUG] Doc {i+1} metadata: {doc.metadata}")
                    logger.debug(f"[DEBUG] Doc {i+1} preview: {doc.page_content[:200]}...")
            except Exception as e:
                logger.error(f"Error during test retrieval: {str(e)}", exc_info=True)
        
        return retriever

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
            
            # Map of filter field names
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