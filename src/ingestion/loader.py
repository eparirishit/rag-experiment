import pandas as pd
from typing import List
from langchain_core.documents import Document
from src.config import settings
from src.ingestion.chunker import SmartChunker
from src.logging_config import get_logger

logger = get_logger(__name__)

class ExcelLoader:
    def __init__(self):
        self.chunker = SmartChunker()
        logger.info("ExcelLoader initialized")

    def load_directory(self) -> List[Document]:
        all_docs = []
        files = list(settings.DATA_DIR.glob("**/*.xlsx"))
        print(f"📂 Found {len(files)} Excel files")
        logger.info(f"Found {len(files)} Excel files in {settings.DATA_DIR}")

        for file in files:
            print(f"   Processing: {file.name}")
            logger.info(f"Processing file: {file.name}")
            try:
                raw_docs = self._process_file(file)
                logger.debug(f"Loaded {len(raw_docs)} raw documents from {file.name}")
                
                # Apply chunking immediately after loading a file
                chunked_docs = self.chunker.process(raw_docs)
                logger.info(f"Chunked {len(raw_docs)} docs into {len(chunked_docs)} chunks from {file.name}")
                all_docs.extend(chunked_docs)
            except Exception as e:
                logger.error(f"Error processing {file.name}: {str(e)}", exc_info=True)
                print(f"   ❌ Error: {file.name} - see logs for details")
        
        logger.info(f"Total documents loaded and chunked: {len(all_docs)}")
        return all_docs

    def _process_file(self, file_path) -> List[Document]:
        logger.debug(f"Reading Excel file: {file_path}")
        df = pd.read_excel(file_path)
        logger.debug(f"Loaded {len(df)} rows from {file_path.name}")
        
        # Clean Data - selective fillna for string columns only
        string_cols = df.select_dtypes(include=['object']).columns
        df[string_cols] = df[string_cols].fillna("")
        
        # Get column mapping from config
        col_map = settings.COLUMN_MAPPING
        
        docs = []
        for idx, row in df.iterrows():
            # Robust extraction using configurable column mapping
            content = (
                f"Project: {row.get(col_map.get('project_name', 'Project Name'), 'Unknown')}\n"
                f"Subcontractor: {row.get(col_map.get('subcontractor', 'Subcontractor'), 'Unknown')}\n"
                f"Scope Title: {row.get(col_map.get('scope_title', 'Scope Title'), '')}\n"
                f"--- Description ---\n"
                f"{row.get(col_map.get('description', 'Description Clean'), '')}\n"
                f"--- Inclusions ---\n"
                f"{row.get(col_map.get('inclusions', 'Inclusions'), '')}\n"
                f"--- Exclusions ---\n"
                f"{row.get(col_map.get('exclusions', 'Exclusions'), '')}"
            )
            
            meta = {
                "source_file": file_path.name,
                "row_index": idx,
                "project_id": str(row.get(col_map.get('project_id', 'Project_ID'), 'Unknown')).replace(".0", ""),
                "subcontractor": str(row.get(col_map.get('subcontractor', 'Subcontractor'), 'Unknown'))
            }
            
            if idx < 2:  # Log first 2 rows for debugging
                logger.debug(f"Sample metadata (row {idx}): {meta}")
            
            docs.append(Document(page_content=content, metadata=meta))
        
        logger.info(f"Processed {len(docs)} documents from {file_path.name}")
        return docs