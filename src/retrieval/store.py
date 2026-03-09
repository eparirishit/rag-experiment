"""
Vector Store Manager for Construction RAG System.

Provides ChromaDB operations including:
- Document ingestion with batching and rate limit retries
- Similarity search with scores
- Hybrid search (semantic + keyword)
"""
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from src.config import settings
from src.embeddings.factory import EmbeddingProviderFactory
from typing import List, Tuple
from langchain_core.documents import Document
from src.logging_config import get_logger
import time
import functools
import openai

logger = get_logger(__name__)


def retry_on_rate_limit(max_retries: int = None, base_delay: int = None):
    """
    Decorator to retry function on rate limit errors with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts (default from settings)
        base_delay: Base delay in seconds for exponential backoff (default from settings)
    """
    if max_retries is None:
        max_retries = settings.RATE_LIMIT_RETRY_MAX
    if base_delay is None:
        base_delay = settings.RATE_LIMIT_BASE_DELAY
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except openai.RateLimitError as e:
                    if attempt == max_retries - 1:
                        logger.error(f"Rate limit exceeded after {max_retries} attempts")
                        raise
                    
                    delay = base_delay * (2 ** attempt)
                    logger.warning(
                        f"Rate limit hit (attempt {attempt + 1}/{max_retries}). "
                        f"Retrying in {delay} seconds..."
                    )
                    print(f"\nRate limit reached. Waiting {delay}s before retry...")
                    
                    for remaining in range(delay, 0, -10):
                        print(f"   Retrying in {remaining}s...", end="\r")
                        time.sleep(min(10, remaining))
                    print(f"   Retrying now..." + " " * 20)
                    
            return func(*args, **kwargs)
        return wrapper
    return decorator


class VectorStoreManager:
    """
    Manages ChromaDB vector store operations with hybrid search capabilities.
    
    Supports:
    - Pure vector (semantic) search
    - Hybrid search combining vector + BM25 keyword matching
    - Multiple embedding providers (OpenAI, Azure OpenAI)
    """
    
    def __init__(self):
        """Initialize VectorStoreManager with embedding provider from factory."""
        try:
            provider = EmbeddingProviderFactory.create_provider(
                settings.EMBEDDING_PROVIDER,
                settings.EMBEDDING_MODEL
            )
            
            provider_info = provider.get_provider_info()
            
            self.embedding_function = provider.get_embeddings()
            self.provider_name = provider.get_provider_name()
            self.model_name = provider.get_model_name()
            self.persist_dir = str(settings.CHROMA_DB_DIR)
            self._bm25_index = None
            self._bm25_docs = None
            
            logger.info("=" * 60)
            logger.info("Embedding Provider Initialized")
            logger.info(f"   Type: {provider_info.get('type', 'Unknown')}")
            logger.info(f"   Model: {provider_info.get('model', 'Unknown')}")
            if 'base_url' in provider_info:
                logger.info(f"   Base URL: {provider_info['base_url']}")
            if 'api_version' in provider_info:
                logger.info(f"   API Version: {provider_info['api_version']}")
            logger.info(f"   Persist Dir: {self.persist_dir}")
            logger.info("=" * 60)
            
        except ValueError as e:
            logger.error(f"Failed to initialize embedding provider: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during provider initialization: {e}", exc_info=True)
            raise ValueError(f"Failed to initialize embedding provider: {e}")

    def get_store(self):
        logger.debug(f"Getting Chroma store from {self.persist_dir}")
        try:
            store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding_function,
                collection_name=settings.COLLECTION_NAME
            )
            collection = store._collection
            count = collection.count()
            logger.info(f"Connected to collection '{settings.COLLECTION_NAME}' with {count} documents")
            return store
        except Exception as e:
            logger.error(f"Error accessing vector store: {str(e)}", exc_info=True)
            raise

    def get_stats(self) -> dict:
        """Get ChromaDB collection statistics."""
        try:
            store = self.get_store()
            collection = store._collection
            return {
                "collection": settings.COLLECTION_NAME,
                "document_count": collection.count(),
            }
        except Exception as e:
            return {"error": str(e)}

    def ingest_documents(self, documents: List[Document], batch_size: int = None):
        if batch_size is None:
            batch_size = settings.BATCH_SIZE
        
        total_docs = len(documents)
        logger.info(f"Starting ingestion of {total_docs} documents into ChromaDB (batch_size={batch_size})...")
        print(f"Ingesting {total_docs} documents into ChromaDB...")
        
        if documents:
            logger.debug(f"Sample document metadata: {documents[0].metadata}")
            logger.debug(f"Sample content preview: {documents[0].page_content[:200]}...")
        
        try:
            store = self.get_store()
            
            total_batches = (total_docs + batch_size - 1) // batch_size
            logger.info(f"Collection: {settings.COLLECTION_NAME}")
            print(f"Collection: {settings.COLLECTION_NAME}\n")
            successful = 0
            for i in range(0, total_docs, batch_size):
                batch = documents[i:i + batch_size]
                batch_num = (i // batch_size) + 1
                
                @retry_on_rate_limit()
                def ingest_batch():
                    store.add_documents(batch)
                
                ingest_batch()
                successful += len(batch)
                logger.info(f"Ingested batch {batch_num}/{total_batches} ({len(batch)} documents)")
                
                if batch_num % 5 == 0 or batch_num == total_batches:
                    print(f"   Progress: {min(i + batch_size, total_docs)}/{total_docs} documents")
                
                if i + batch_size < total_docs and settings.BATCH_DELAY > 0:
                    time.sleep(settings.BATCH_DELAY)
            
            logger.info("Ingestion completed successfully")
            print("Ingestion Complete.")
            
            collection = store._collection
            final_count = collection.count()
            logger.info(f"Collection now contains {final_count} total documents")
            
            self._bm25_index = None
            self._bm25_docs = None
            
            return {"total": total_docs, "successful": successful}
            
        except Exception as e:
            logger.error(f"Error during ingestion: {str(e)}", exc_info=True)
            print(f"Ingestion failed: {e}")
            raise

    def get_retriever(self, search_kwargs: dict = None):
        if search_kwargs is None:
            search_kwargs = {"k": 5}
        
        logger.debug(f"Creating retriever with search_kwargs: {search_kwargs}")
        
        if 'filter' in search_kwargs:
            logger.info(f"Retriever configured with filters: {search_kwargs['filter']}")
        
        return self.get_store().as_retriever(search_kwargs=search_kwargs)

    def similarity_search_with_scores(self, query: str, k: int = 5, filter_dict: dict = None):
        """
        Perform similarity search and return documents with relevance scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional metadata filters
        
        Returns:
            List of tuples (Document, relevance_score)
        """
        logger.info(f"Similarity search with scores: query='{query}', k={k}, filter={filter_dict}")
        store = self.get_store()
        
        try:
            if filter_dict:
                results = store.similarity_search_with_relevance_scores(
                    query, k=k, filter=filter_dict
                )
            else:
                results = store.similarity_search_with_relevance_scores(query, k=k)
            
            logger.info(f"Found {len(results)} documents with scores")
            for i, (doc, score) in enumerate(results):
                logger.debug(f"Doc {i+1}: score={score:.4f}, metadata={doc.metadata}")
            
            return results
        except Exception as e:
            logger.error(f"Error in similarity search: {str(e)}", exc_info=True)
            return []

    def hybrid_search(
        self, 
        query: str, 
        k: int = 10, 
        filter_dict: dict = None,
        vector_weight: float = 0.5,
        keyword_weight: float = 0.5
    ) -> List[Tuple[Document, float]]:
        """
        Perform hybrid search combining vector (semantic) and BM25 (keyword) search.
        
        Uses Reciprocal Rank Fusion (RRF) to combine results from both methods.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional metadata filters (applied to vector search)
            vector_weight: Weight for vector search results (0-1)
            keyword_weight: Weight for keyword search results (0-1)
        
        Returns:
            List of tuples (Document, combined_score)
        """
        logger.info(f"Hybrid search: query='{query}', k={k}, filter={filter_dict}, "
                   f"weights=(vector={vector_weight}, keyword={keyword_weight})")
        
        vector_results = self.similarity_search_with_scores(query, k=k*2, filter_dict=filter_dict)
        keyword_results = self._bm25_search(query, k=k*2, filter_dict=filter_dict)
        
        combined = self._reciprocal_rank_fusion(
            vector_results, 
            keyword_results,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight
        )
        
        top_results = combined[:k]
        
        logger.info(f"Hybrid search returned {len(top_results)} documents")
        for i, (doc, score) in enumerate(top_results):
            logger.debug(f"Hybrid Doc {i+1}: score={score:.4f}, metadata={doc.metadata}")
        
        return top_results

    def _bm25_search(
        self, 
        query: str, 
        k: int = 10, 
        filter_dict: dict = None
    ) -> List[Tuple[Document, float]]:
        """
        Perform BM25 keyword search.
        
        Builds index from ChromaDB on first call, then caches for performance.
        """
        logger.debug(f"BM25 search: query='{query}', k={k}")
        
        try:
            if self._bm25_index is None or self._bm25_docs is None:
                self._build_bm25_index(filter_dict)
            
            if not self._bm25_docs:
                logger.warning("No documents for BM25 search")
                return []
            
            query_tokens = query.lower().split()
            scores = self._bm25_index.get_scores(query_tokens)
            
            doc_scores = []
            for i, score in enumerate(scores):
                doc = self._bm25_docs[i]
                
                if filter_dict:
                    match = all(
                        str(doc.metadata.get(key, '')).lower() == str(value).lower()
                        for key, value in filter_dict.items()
                    )
                    if not match:
                        continue
                
                if score > 0:
                    doc_scores.append((doc, score))
            
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            if doc_scores:
                max_score = doc_scores[0][1]
                if max_score > 0:
                    doc_scores = [(doc, score / max_score) for doc, score in doc_scores]
            
            logger.debug(f"BM25 found {len(doc_scores)} matching documents")
            return doc_scores[:k]
            
        except Exception as e:
            logger.error(f"BM25 search error: {str(e)}", exc_info=True)
            return []

    def _build_bm25_index(self, filter_dict: dict = None):
        """Build BM25 index from ChromaDB documents."""
        logger.info("Building BM25 index from ChromaDB...")
        
        store = self.get_store()
        collection = store._collection
        
        limit = min(collection.count(), 10000)
        results = collection.get(limit=limit, include=['documents', 'metadatas'])
        
        self._bm25_docs = []
        corpus = []
        
        for doc_content, metadata in zip(results['documents'], results['metadatas']):
            doc = Document(page_content=doc_content, metadata=metadata)
            self._bm25_docs.append(doc)
            tokens = doc_content.lower().split()
            corpus.append(tokens)
        
        self._bm25_index = BM25Okapi(corpus)
        logger.info(f"BM25 index built with {len(corpus)} documents")

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple[Document, float]],
        keyword_results: List[Tuple[Document, float]],
        vector_weight: float = 0.5,
        keyword_weight: float = 0.5,
        k: int = 60
    ) -> List[Tuple[Document, float]]:
        """
        Combine results using Reciprocal Rank Fusion.
        
        RRF Score = sum(weight / (k + rank)) for each result list
        """
        doc_scores = {}
        doc_objects = {}
        
        for rank, (doc, score) in enumerate(vector_results):
            doc_key = self._get_doc_key(doc)
            rrf_score = vector_weight / (k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score
            doc_objects[doc_key] = doc
        
        for rank, (doc, score) in enumerate(keyword_results):
            doc_key = self._get_doc_key(doc)
            rrf_score = keyword_weight / (k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score
            doc_objects[doc_key] = doc
        
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [(doc_objects[doc_key], score) for doc_key, score in sorted_docs]

    def _get_doc_key(self, doc: Document) -> str:
        """Generate unique key for document deduplication."""
        meta = doc.metadata
        return f"{meta.get('project_id', '')}-{meta.get('subcontractor', '')}-{meta.get('row_index', '')}"
