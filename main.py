"""
Main entry point for Inclusion Agent System.

Supports:
- ingest: Parse Excel files and upload to ChromaDB
- chat: Interactive CLI chat using ChromaDB + OpenAI/Azure
"""
import sys
import argparse
from dotenv import load_dotenv

# Load .env early so credentials are available via os.getenv()
load_dotenv()

from src.config import settings, setup_langsmith
from src.ingestion.loader import ExcelLoader
from src.retrieval.store import VectorStoreManager
from src.generation.chain import ConstructionRAG
from src.logging_config import setup_logging, get_logger

# Initialize logging and LangSmith at startup
setup_logging(log_level="DEBUG", log_to_file=True)
setup_langsmith()
logger = get_logger(__name__)


def run_ingest():
    """Parse Excel files and upload to ChromaDB using ExcelLoader + SmartChunker."""
    logger.info("=" * 80)
    logger.info("STARTING DATA INGESTION PROCESS")
    logger.info("=" * 80)
    print("Starting Data Ingestion...")
    
    try:
        loader = ExcelLoader()
        docs = loader.load_directory()
        
        if not docs:
            logger.warning("No documents found to ingest")
            print("No documents found. Check your 'data/' folder.")
            return
        
        logger.info(f"Loaded {len(docs)} total documents")
        manager = VectorStoreManager()
        manager.ingest_documents(docs)
        
        logger.info("Ingestion process completed successfully")
    except Exception as e:
        logger.error(f"Fatal error during ingestion: {str(e)}", exc_info=True)
        print(f"Ingestion failed: {e}")
        sys.exit(1)


def run_chat():
    """Run interactive CLI chat using ChromaDB + OpenAI/Azure."""
    logger.info("=" * 80)
    logger.info("STARTING CHAT INTERFACE")
    logger.info("=" * 80)
    
    try:
        rag = ConstructionRAG()
        print("\nConstruction Assistant Ready")
        print("=" * 60)
        print("Type your questions below (or 'exit' to quit)")
        print("All detailed logs are saved to logs/")
        print("=" * 60)
        logger.info("Chat interface ready")
        
        while True:
            query = input("\n\nYou: ")
            if query.lower() in ["exit", "q", "quit"]:
                print("\nGoodbye!")
                logger.info("User exited chat")
                break
            
            if not query.strip():
                continue
            
            logger.info(f"User query: '{query}'")
            print("\nAssistant: ", end="", flush=True)
            
            try:
                for chunk in rag.generate_response(query):
                    print(chunk, end="", flush=True)
                print()
                logger.info("Response completed")
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}", exc_info=True)
                print(f"\nError occurred. Check logs/rag_*.log for details")
                
    except Exception as e:
        logger.error(f"Fatal error in chat interface: {str(e)}", exc_info=True)
        print(f"Chat failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inclusion Agent with ChromaDB + OpenAI/Azure")
    parser.add_argument("mode", choices=["ingest", "chat"], help="Run 'ingest' to load data or 'chat' to talk.")
    args = parser.parse_args()
    
    logger.info(f"Application started in '{args.mode}' mode")

    if args.mode == "ingest":
        run_ingest()
    elif args.mode == "chat":
        run_chat()
