"""
Debug utilities for the RAG system.
Provides tools to inspect the vector database and test retrieval.
"""
from src.retrieval.store import VectorStoreManager
from src.logging_config import get_logger

logger = get_logger(__name__)

def inspect_collection():
    """
    Inspect the ChromaDB collection to see what's stored.
    """
    print("\n" + "="*80)
    print("CHROMADB COLLECTION INSPECTION")
    print("="*80)
    
    try:
        manager = VectorStoreManager()
        store = manager.get_store()
        collection = store._collection
        
        # Get count
        count = collection.count()
        print(f"\n📊 Total documents: {count}")
        
        # Get sample documents
        print(f"\n📄 Sample Documents (first 5):\n")
        results = collection.get(limit=5, include=['metadatas', 'documents'])
        
        for i, (doc_id, metadata, document) in enumerate(zip(
            results['ids'], 
            results['metadatas'], 
            results['documents']
        )):
            print(f"\n--- Document {i+1} ---")
            print(f"ID: {doc_id}")
            print(f"Metadata: {metadata}")
            print(f"Content preview: {document[:200]}...")
            print("-" * 80)
        
        # Get unique project_ids
        all_results = collection.get(include=['metadatas'])
        project_ids = set()
        subcontractors = set()
        
        for metadata in all_results['metadatas']:
            if 'project_id' in metadata:
                project_ids.add(metadata['project_id'])
            if 'subcontractor' in metadata:
                subcontractors.add(metadata['subcontractor'])
        
        print(f"\n🔍 Unique Project IDs: {sorted(project_ids)}")
        print(f"🔍 Unique Subcontractors: {sorted(subcontractors)}")
        
    except Exception as e:
        logger.error(f"Error inspecting collection: {str(e)}", exc_info=True)
        print(f"❌ Error: {e}")

def test_retrieval(query: str, filter_dict: dict = None):
    """
    Test retrieval with a specific query and optional filters.
    
    Args:
        query: The search query
        filter_dict: Optional filter dict like {'project_id': '101'}
    """
    print("\n" + "="*80)
    print("RETRIEVAL TEST")
    print("="*80)
    print(f"\n🔍 Query: {query}")
    
    if filter_dict:
        print(f"📌 Filters: {filter_dict}")
    
    try:
        manager = VectorStoreManager()
        search_kwargs = {"k": 5}
        
        if filter_dict:
            search_kwargs["filter"] = filter_dict
        
        retriever = manager.get_retriever(search_kwargs=search_kwargs)
        docs = retriever.invoke(query)
        
        print(f"\n✅ Retrieved {len(docs)} documents\n")
        
        for i, doc in enumerate(docs):
            print(f"\n--- Document {i+1} ---")
            print(f"Metadata: {doc.metadata}")
            print(f"Content: {doc.page_content[:300]}...")
            print("-" * 80)
            
    except Exception as e:
        logger.error(f"Error testing retrieval: {str(e)}", exc_info=True)
        print(f"❌ Error: {e}")

def compare_filtered_vs_unfiltered(query: str, filter_dict: dict):
    """
    Compare retrieval results with and without filters.
    
    Args:
        query: The search query
        filter_dict: Filter dict like {'project_id': '101'}
    """
    print("\n" + "="*80)
    print("FILTERED vs UNFILTERED COMPARISON")
    print("="*80)
    print(f"\n🔍 Query: {query}")
    print(f"📌 Filter: {filter_dict}")
    
    try:
        manager = VectorStoreManager()
        
        # Unfiltered
        print("\n\n🔓 UNFILTERED RETRIEVAL:")
        print("-" * 80)
        retriever_unfiltered = manager.get_retriever(search_kwargs={"k": 5})
        docs_unfiltered = retriever_unfiltered.invoke(query)
        print(f"Retrieved: {len(docs_unfiltered)} documents")
        for i, doc in enumerate(docs_unfiltered):
            print(f"  {i+1}. project_id={doc.metadata.get('project_id')}, "
                  f"subcontractor={doc.metadata.get('subcontractor')}")
        
        # Filtered
        print("\n\n🔒 FILTERED RETRIEVAL:")
        print("-" * 80)
        retriever_filtered = manager.get_retriever(search_kwargs={"k": 5, "filter": filter_dict})
        docs_filtered = retriever_filtered.invoke(query)
        print(f"Retrieved: {len(docs_filtered)} documents")
        
        if not docs_filtered:
            print("  ⚠️  NO DOCUMENTS MATCHED THE FILTER!")
            print("  Possible reasons:")
            print("    1. Metadata key mismatch (check exact key name)")
            print("    2. Value format mismatch (check exact value)")
            print("    3. No documents exist with that filter value")
        else:
            for i, doc in enumerate(docs_filtered):
                print(f"  {i+1}. project_id={doc.metadata.get('project_id')}, "
                      f"subcontractor={doc.metadata.get('subcontractor')}")
        
    except Exception as e:
        logger.error(f"Error in comparison: {str(e)}", exc_info=True)
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m src.debug_utils inspect")
        print("  python -m src.debug_utils test 'your query here'")
        print("  python -m src.debug_utils test 'your query' --filter project_id=101")
        print("  python -m src.debug_utils compare 'your query' --filter project_id=101")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "inspect":
        inspect_collection()
    
    elif command == "test":
        if len(sys.argv) < 3:
            print("Please provide a query")
            sys.exit(1)
        
        query = sys.argv[2]
        filter_dict = None
        
        # Parse filter if provided
        if len(sys.argv) > 3 and sys.argv[3] == "--filter":
            filter_str = sys.argv[4]
            key, value = filter_str.split("=")
            filter_dict = {key: value}
        
        test_retrieval(query, filter_dict)
    
    elif command == "compare":
        if len(sys.argv) < 5:
            print("Please provide query and --filter")
            sys.exit(1)
        
        query = sys.argv[2]
        filter_str = sys.argv[4]
        key, value = filter_str.split("=")
        filter_dict = {key: value}
        
        compare_filtered_vs_unfiltered(query, filter_dict)
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)
