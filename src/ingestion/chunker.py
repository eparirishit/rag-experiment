import tiktoken
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings
from src.logging_config import get_logger

logger = get_logger(__name__)

class SmartChunker:
    def __init__(self):
        self.encoder = tiktoken.get_encoding(settings.ENCODING_NAME)
        # Use tiktoken-based splitter for consistent token counting
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=settings.ENCODING_NAME,
            chunk_size=settings.CHUNK_SIZE_LIMIT,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        logger.info(f"SmartChunker initialized - chunk_size: {settings.CHUNK_SIZE_LIMIT}, overlap: {settings.CHUNK_OVERLAP}")

    def process(self, documents: List[Document]) -> List[Document]:
        logger.debug(f"Processing {len(documents)} documents for chunking")
        final_docs = []
        split_count = 0
        
        for doc in documents:
            token_count = self._get_token_count(doc.page_content)
            if token_count < settings.CHUNK_SIZE_LIMIT:
                final_docs.append(doc)
            else:
                logger.debug(f"Document exceeds limit ({token_count} tokens), splitting...")
                split_docs = self._split_large_doc(doc)
                final_docs.extend(split_docs)
                split_count += 1
                logger.debug(f"Split into {len(split_docs)} chunks")
        
        logger.info(f"Chunking complete: {len(documents)} docs -> {len(final_docs)} chunks ({split_count} docs split)")
        return final_docs

    def _get_token_count(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def _split_large_doc(self, doc: Document) -> List[Document]:
        # Logic to preserve Project ID header while splitting body
        parts = doc.page_content.split("--- Description ---")
        
        if len(parts) == 2:
            header, body = parts[0], "--- Description ---" + parts[1]
        else:
            # Fallback
            header = f"Project: {doc.metadata.get('project_id')}\nSubcontractor: {doc.metadata.get('subcontractor')}\n"
            body = doc.page_content

        chunks = self.splitter.split_text(body)
        split_docs = []
        total_chunks = len(chunks)
        
        logger.debug(f"Creating {total_chunks} chunks from document (metadata: {doc.metadata})")
        for i, chunk in enumerate(chunks):
            new_content = f"{header}\n[Part {i+1}/{total_chunks}]\n{chunk}"
            new_meta = doc.metadata.copy()
            new_meta.update({
                "chunk_index": i,
                "total_chunks": total_chunks,
                "parent_doc": True
            })
            split_docs.append(Document(page_content=new_content, metadata=new_meta))
            
        return split_docs