"""
Ingestion Module - Data Loading and Processing

Classes:
    ExcelLoader: Loads construction data from Excel files
    SmartChunker: Splits large documents while preserving context
"""
# Lazy imports to avoid circular dependencies
# Use: from src.ingestion.loader import ExcelLoader
# Use: from src.ingestion.chunker import SmartChunker

__all__ = ['ExcelLoader', 'SmartChunker']
