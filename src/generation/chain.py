from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from src.config import settings
from src.generation.prompts import CONSTRUCTION_PROMPT
from src.retrieval.router import QueryRouter
from src.retrieval.store import VectorStoreManager
from src.logging_config import get_logger

logger = get_logger(__name__)

class ConstructionRAG:
    def __init__(self):
        self.router = QueryRouter()
        self.vector_manager = VectorStoreManager()
        self.llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0.2)
        self._last_retrieved_docs = []  # Store for metadata display
        logger.info(f"ConstructionRAG initialized with model: {settings.LLM_MODEL}")

    def generate_response(self, user_query: str, show_sources: bool = True):
        """
        Generate a response with optional source metadata display.
        
        Args:
            user_query: The user's question
            show_sources: If True, yield source metadata after the response
        """
        logger.info(f"Processing query: '{user_query}'")
        
        try:
            # 1. Get filter info from router
            filters = self.router.get_filters_for_query(user_query)
            
            # 2. Retrieve documents with relevance scores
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
            
            # 3. Format context for LLM
            docs = [doc for doc, score in docs_with_scores]
            context = self._format_docs(docs)
            
            # 4. Build and execute chain
            chain = (
                {"context": lambda x: context, "question": RunnablePassthrough()}
                | CONSTRUCTION_PROMPT
                | self.llm
                | StrOutputParser()
            )
            
            logger.info("Executing chain and streaming response")
            yield from chain.stream(user_query)
            
            # 5. Yield source metadata if requested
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
        
        # Log retrieved documents for debugging
        for i, doc in enumerate(docs):
            logger.debug(f"Doc {i+1} metadata: {doc.metadata}")
            logger.debug(f"Doc {i+1} content preview: {doc.page_content[:150]}...")
        
        formatted = "\n\n".join([d.page_content for d in docs])
        logger.debug(f"Total context length: {len(formatted)} characters")
        
        return formatted

    def _format_sources(self, docs_with_scores):
        """Format source documents with metadata and relevance scores."""
        yield "\n\n" + "─" * 50
        yield "\n📚 **Sources** (Relevance Scores):\n"
        
        seen = set()  # Deduplicate by project + subcontractor
        for i, (doc, score) in enumerate(docs_with_scores, 1):
            meta = doc.metadata
            
            # Create unique key for deduplication
            key = (
                meta.get('project_id', meta.get('project_number', 'Unknown')),
                meta.get('subcontractor', 'Unknown')
            )
            
            if key in seen:
                continue
            seen.add(key)
            
            # Format relevance as percentage
            relevance_pct = score * 100
            
            # Extract relevant metadata
            project = meta.get('project_id', meta.get('project_number', 'Unknown'))
            subcontractor = meta.get('subcontractor', 'Unknown').strip()
            source_file = meta.get('source_file', 'Unknown')
            
            yield f"\n  {i}. **{subcontractor}**"
            yield f"\n     • Project ID: {project}"
            yield f"\n     • Relevance: {relevance_pct:.1f}%"
            yield f"\n     • Source: {source_file}"
        
        yield "\n" + "─" * 50 + "\n"
    
    def get_last_sources(self):
        """Return the last retrieved documents with scores for programmatic access."""
        return self._last_retrieved_docs