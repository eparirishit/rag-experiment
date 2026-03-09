from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, AzureChatOpenAI
from src.config import settings
from src.generation.prompts import CONSTRUCTION_PROMPT
from src.retrieval.router import QueryRouter
from src.retrieval.store import VectorStoreManager
from src.logging_config import get_logger
from src.embeddings.credentials import CredentialManager
from src.embeddings.providers import normalize_azure_endpoint

logger = get_logger(__name__)

class ConstructionRAG:
    def __init__(self, vector_manager=None):
        """
        Initialize ConstructionRAG with optional VectorStoreManager dependency.
        
        Args:
            vector_manager: Optional VectorStoreManager instance. If None, creates new one.
        """
        self.vector_manager = vector_manager or VectorStoreManager()
        self.router = QueryRouter(vector_manager=self.vector_manager)
        self.llm = self._initialize_llm()
        self._last_retrieved_docs = []
        logger.info(f"ConstructionRAG initialized with model: {settings.LLM_MODEL}")

    def _initialize_llm(self):
        """Initialize the LLM based on configured provider."""
        if settings.LLM_PROVIDER == "azure":
            cred_manager = CredentialManager()
            creds = cred_manager.get_azure_credentials()
            base_url = normalize_azure_endpoint(creds["base_url"])
            
            logger.info(f"Initializing Azure Chat OpenAI: {settings.LLM_MODEL}")
            return AzureChatOpenAI(
                azure_deployment=settings.LLM_MODEL,
                azure_endpoint=base_url,
                api_key=creds["api_key"],
                api_version=creds.get("api_version", settings.AZURE_OPENAI_API_VERSION),
                temperature=settings.LLM_TEMPERATURE,
            )
        else:
            cred_manager = CredentialManager()
            api_key = cred_manager.get_openai_api_key()
            
            logger.info(f"Initializing OpenAI Chat: {settings.LLM_MODEL}")
            return ChatOpenAI(
                model=settings.LLM_MODEL,
                openai_api_key=api_key,
                temperature=settings.LLM_TEMPERATURE,
            )

    def generate_response(self, user_query: str, show_sources: bool = True):
        """
        Generate a response with optional source metadata display.
        
        Args:
            user_query: The user's question
            show_sources: If True, yield source metadata after the response
        """
        logger.info(f"Processing query: '{user_query}'")
        
        try:
            filters = self.router.get_filters_for_query(user_query)
            
            docs_with_scores = self.vector_manager.similarity_search_with_scores(
                query=user_query,
                k=settings.RETRIEVAL_K,
                filter_dict=filters if filters else None
            )
            
            self._last_retrieved_docs = docs_with_scores
            
            if not docs_with_scores:
                logger.warning("No documents retrieved!")
                yield "I cannot find that information in the database."
                return
            
            docs = [doc for doc, score in docs_with_scores]
            context = self._format_docs(docs)
            
            chain = (
                {"context": lambda x: context, "question": RunnablePassthrough()}
                | CONSTRUCTION_PROMPT
                | self.llm
                | StrOutputParser()
            )
            
            logger.info("Executing chain and streaming response")
            yield from chain.stream(user_query)
            
            if show_sources and docs_with_scores:
                yield from self._format_sources(docs_with_scores)
                
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}", exc_info=True)
            yield f"Error: {str(e)}"

    def _format_docs(self, docs):
        logger.info(f"Formatting {len(docs)} documents for context")
        
        if not docs:
            logger.warning("No documents retrieved!")
            return "No relevant information found in the database."
        
        for i, doc in enumerate(docs):
            logger.debug(f"Doc {i+1} metadata: {doc.metadata}")
            logger.debug(f"Doc {i+1} content preview: {doc.page_content[:150]}...")
        
        formatted = "\n\n".join([d.page_content for d in docs])
        logger.debug(f"Total context length: {len(formatted)} characters")
        
        return formatted

    def _format_sources(self, docs_with_scores):
        """Format source documents with metadata and relevance scores."""
        yield "\n\n" + "─" * 50
        yield "\n**Sources** (Relevance Scores):\n"
        
        seen = set()
        for i, (doc, score) in enumerate(docs_with_scores, 1):
            meta = doc.metadata
            
            key = (
                meta.get('project_id', meta.get('project_number', 'Unknown')),
                meta.get('subcontractor', 'Unknown')
            )
            
            if key in seen:
                continue
            seen.add(key)
            
            relevance_pct = score * 100
            
            project = meta.get('project_id', meta.get('project_number', 'Unknown'))
            subcontractor = meta.get('subcontractor', 'Unknown').strip()
            source_file = meta.get('source_file', 'Unknown')
            
            yield f"\n  {i}. **{subcontractor}**"
            yield f"\n     - Project ID: {project}"
            yield f"\n     - Relevance: {relevance_pct:.1f}%"
            yield f"\n     - Source: {source_file}"
        
        yield "\n" + "─" * 50 + "\n"
    
    def get_last_sources(self):
        """Return the last retrieved documents with scores for programmatic access."""
        return self._last_retrieved_docs
