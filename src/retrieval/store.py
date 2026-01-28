"""
Vector Store Manager for Construction RAG System.

Provides ChromaDB operations including:
- Document ingestion with batching
- Similarity search with scores
- Hybrid search (semantic + keyword)
"""
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
from src.config import settings
from typing import List, Tuple
from langchain_core.documents import Document
from src.logging_config import get_logger

logger = get_logger(__name__)


class VectorStoreManager:
    """
    Manages ChromaDB vector store operations with hybrid search capabilities.
    
    Supports:
    - Pure vector (semantic) search
    - Hybrid search combining vector + BM25 keyword matching
    """
    
    def __init__(self):
        self.embedding_function = OpenAIEmbeddings(model=settings.EMBEDDING_MODEL)
        self.persist_dir = str(settings.CHROMA_DB_DIR)
        self._bm25_index = None
        self._bm25_docs = None
        logger.info(f"VectorStoreManager initialized - persist_dir: {self.persist_dir}")


    def get_store(self):
        logger.debug(f"Getting Chroma store from {self.persist_dir}")
        try:
            store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding_function,
                collection_name=settings.COLLECTION_NAME
            )
            # Get collection stats
            collection = store._collection
            count = collection.count()
            logger.info(f"Connected to collection '{settings.COLLECTION_NAME}' with {count} documents")
            return store
        except Exception as e:
            logger.error(f"Error accessing vector store: {str(e)}", exc_info=True)
            raise

    def ingest_documents(self, documents: List[Document], batch_size: int = None):
        if batch_size is None:
            batch_size = settings.BATCH_SIZE
        
        total_docs = len(documents)
        logger.info(f"Starting ingestion of {total_docs} documents into ChromaDB (batch_size={batch_size})...")
        print(f"🚀 Ingesting {total_docs} documents into ChromaDB...")
        
        # Log sample metadata to verify structure
        if documents:
            logger.debug(f"Sample document metadata: {documents[0].metadata}")
            logger.debug(f"Sample content preview: {documents[0].page_content[:200]}...")
        
        try:
            store = self.get_store()
            
            # Batch processing for large datasets
            total_batches = (total_docs + batch_size - 1) // batch_size
            for i in range(0, total_docs, batch_size):
                batch = documents[i:i + batch_size]
                batch_num = (i // batch_size) + 1
                
                store.add_documents(batch)
                logger.info(f"Ingested batch {batch_num}/{total_batches} ({len(batch)} documents)")
                
                if batch_num % 5 == 0 or batch_num == total_batches:
                    print(f"   📦 Progress: {min(i + batch_size, total_docs)}/{total_docs} documents")
            
            logger.info("Ingestion completed successfully")
            print("✅ Ingestion Complete.")
            
            # Verify ingestion
            collection = store._collection
            final_count = collection.count()
            logger.info(f"Collection now contains {final_count} total documents")
            
            # Invalidate BM25 cache
            self._bm25_index = None
            self._bm25_docs = None
            
        except Exception as e:
            logger.error(f"Error during ingestion: {str(e)}", exc_info=True)
            print(f"❌ Ingestion failed: {e}")
            raise

    def get_retriever(self, search_kwargs: dict = None):
        if search_kwargs is None:
            search_kwargs = {"k": 5}
        
        logger.debug(f"Creating retriever with search_kwargs: {search_kwargs}")
        
        # Log filter details if present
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
        
        # 1. Vector search
        vector_results = self.similarity_search_with_scores(query, k=k*2, filter_dict=filter_dict)
        
        # 2. BM25 keyword search
        keyword_results = self._bm25_search(query, k=k*2, filter_dict=filter_dict)
        
        # 3. Combine using Reciprocal Rank Fusion (RRF)
        combined = self._reciprocal_rank_fusion(
            vector_results, 
            keyword_results,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight
        )
        
        # Return top k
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
            # Build or get cached BM25 index
            if self._bm25_index is None or self._bm25_docs is None:
                self._build_bm25_index(filter_dict)
            
            if not self._bm25_docs:
                logger.warning("No documents for BM25 search")
                return []
            
            # Tokenize query
            query_tokens = query.lower().split()
            
            # Get BM25 scores
            scores = self._bm25_index.get_scores(query_tokens)
            
            # Create (doc, score) pairs and filter by metadata if needed
            doc_scores = []
            for i, score in enumerate(scores):
                doc = self._bm25_docs[i]
                
                # Apply filter if provided
                if filter_dict:
                    match = all(
                        str(doc.metadata.get(key, '')).lower() == str(value).lower()
                        for key, value in filter_dict.items()
                    )
                    if not match:
                        continue
                
                if score > 0:
                    doc_scores.append((doc, score))
            
            # Sort by score descending
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Normalize scores to 0-1 range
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
        
        # Get all documents (with limit for performance)
        limit = min(collection.count(), 10000)  # Cap at 10k docs
        results = collection.get(limit=limit, include=['documents', 'metadatas'])
        
        self._bm25_docs = []
        corpus = []
        
        for doc_content, metadata in zip(results['documents'], results['metadatas']):
            doc = Document(page_content=doc_content, metadata=metadata)
            self._bm25_docs.append(doc)
            # Tokenize for BM25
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
        
        # Process vector results
        for rank, (doc, score) in enumerate(vector_results):
            doc_key = self._get_doc_key(doc)
            rrf_score = vector_weight / (k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score
            doc_objects[doc_key] = doc
        
        # Process keyword results
        for rank, (doc, score) in enumerate(keyword_results):
            doc_key = self._get_doc_key(doc)
            rrf_score = keyword_weight / (k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score
            doc_objects[doc_key] = doc
        
        # Sort by combined score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [(doc_objects[doc_key], score) for doc_key, score in sorted_docs]

    def _get_doc_key(self, doc: Document) -> str:
        """Generate unique key for document deduplication."""
        meta = doc.metadata
        return f"{meta.get('project_id', '')}-{meta.get('subcontractor', '')}-{meta.get('row_index', '')}"