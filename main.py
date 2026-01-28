import sys
import argparse
from src.ingestion.loader import ExcelLoader
from src.retrieval.store import VectorStoreManager
from src.generation.chain import ConstructionRAG
from src.logging_config import setup_logging, get_logger

# Initialize logging at startup
setup_logging(log_level="DEBUG", log_to_file=True)
logger = get_logger(__name__)

def run_ingest():
    logger.info("=" * 80)
    logger.info("STARTING DATA INGESTION PROCESS")
    logger.info("=" * 80)
    print("🏗️  Starting Data Ingestion...")
    
    try:
        loader = ExcelLoader()
        docs = loader.load_directory()
        
        if not docs:
            logger.warning("No documents found to ingest")
            print("⚠️  No documents found. Check your 'data/' folder.")
            return
        
        logger.info(f"Loaded {len(docs)} total documents")
        manager = VectorStoreManager()
        manager.ingest_documents(docs)
        
        logger.info("Ingestion process completed successfully")
    except Exception as e:
        logger.error(f"Fatal error during ingestion: {str(e)}", exc_info=True)
        print(f"❌ Ingestion failed: {e}")
        sys.exit(1)

def run_chat():
    logger.info("=" * 80)
    logger.info("STARTING CHAT INTERFACE")
    logger.info("=" * 80)
    
    try:
        rag = ConstructionRAG()
        print("\n💬 Construction Assistant Ready")
        print("=" * 60)
        print("Type your questions below (or 'exit' to quit)")
        print("All detailed logs are saved to logs/")
        print("=" * 60)
        logger.info("Chat interface ready")
        
        while True:
            query = input("\n\nYou: ")
            if query.lower() in ["exit", "q", "quit"]:
                print("\n👋 Goodbye!")
                logger.info("User exited chat")
                break
            
            if not query.strip():
                continue
            
            logger.info(f"User query: '{query}'")
            print("\nAssistant: ", end="", flush=True)
            
            try:
                for chunk in rag.generate_response(query):
                    print(chunk, end="", flush=True)
                print()  # New line after response
                logger.info("Response completed")
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}", exc_info=True)
                print(f"\n❌ Error occurred. Check logs/rag_*.log for details")
    except Exception as e:
        logger.error(f"Fatal error in chat interface: {str(e)}", exc_info=True)
        print(f"❌ Chat failed. Check logs for details.")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["ingest", "chat"], help="Run 'ingest' to load data or 'chat' to talk.")
    args = parser.parse_args()
    
    logger.info(f"Application started in '{args.mode}' mode")

    if args.mode == "ingest":
        run_ingest()
    elif args.mode == "chat":
        run_chat()