"""
Chainlit Chat Interface for Construction RAG System.
Run with: chainlit run app.py
"""
import chainlit as cl
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from src.config import settings
from src.retrieval.router import QueryRouter
from src.retrieval.store import VectorStoreManager
from src.generation.prompts import CHAT_PROMPT
from src.logging_config import setup_logging, get_logger

# Initialize logging
setup_logging(log_level="DEBUG", log_to_file=True)
logger = get_logger(__name__)


@cl.on_chat_start
async def on_chat_start():
    """Initialize the chat session with RAG components and memory."""
    logger.info("New chat session started")
    
    # Initialize RAG components
    router = QueryRouter()
    vector_manager = VectorStoreManager()
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0.2, streaming=True)
    
    # Store in user session
    cl.user_session.set("router", router)
    cl.user_session.set("vector_manager", vector_manager)
    cl.user_session.set("llm", llm)
    cl.user_session.set("chat_history", [])  # Conversation memory
    
    # Welcome message
    await cl.Message(
        content="""# Construction Assistant!

I can help you find information about:
- **Subcontractors** and their scope of work
- **Project details** and inclusions/exclusions
- **Metal railings**, HVAC, plumbing, and more

Try asking:
- "What subcontractors handle metal railings?"
- "Tell me about project 101"
- "What does Atlantic Aluminum include in their scope?"
"""
    ).send()
    
    logger.info("Chat session initialized successfully")


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user messages with RAG + conversation memory."""
    user_query = message.content
    logger.info(f"User query: '{user_query}'")
    
    # Get session components
    router = cl.user_session.get("router")
    vector_manager = cl.user_session.get("vector_manager")
    llm = cl.user_session.get("llm")
    chat_history = cl.user_session.get("chat_history")
    
    # Create streaming message
    msg = cl.Message(content="")
    await msg.send()
    
    try:
        # 1. Get filters from query
        filters = router.get_filters_for_query(user_query)
        logger.info(f"Filters: {filters}")
        
        # 2. Retrieve documents with hybrid search (semantic + keyword)
        docs_with_scores = vector_manager.hybrid_search(
            query=user_query,
            k=settings.RETRIEVAL_K,
            filter_dict=filters if filters else None,
            vector_weight=0.6,  # Slightly favor semantic for natural language
            keyword_weight=0.4   # Keyword helps with exact ID matches
        )
        
        if not docs_with_scores:
            logger.warning("No documents retrieved!")
            msg.content = "I couldn't find any relevant information in the database for your query."
            await msg.update()
            return
        
        # 3. Format context with clear structure (no misleading scores to LLM)
        context_parts = []
        for i, (doc, score) in enumerate(docs_with_scores, 1):
            meta = doc.metadata
            # Include key metadata in context for LLM to reference
            header = (
                f"[Document {i}]\n"
                f"Project: {meta.get('project_id', 'N/A')} | "
                f"Subcontractor: {meta.get('subcontractor', 'N/A').strip()}\n"
            )
            context_parts.append(header + doc.page_content)
        context = "\n\n---\n\n".join(context_parts)
        
        logger.info(f"Retrieved {len(docs_with_scores)} documents, context length: {len(context)}")
        
        # 4. Build chain with memory
        chain = CHAT_PROMPT | llm | StrOutputParser()
        
        # 5. Stream response
        full_response = ""
        async for chunk in chain.astream({
            "context": context,
            "chat_history": chat_history,
            "question": user_query
        }):
            full_response += chunk
            await msg.stream_token(chunk)
        
        # 6. Update conversation memory (keep last 10 exchanges)
        chat_history.append(HumanMessage(content=user_query))
        chat_history.append(AIMessage(content=full_response))
        if len(chat_history) > 20:  # 10 exchanges = 20 messages
            chat_history = chat_history[-20:]
        cl.user_session.set("chat_history", chat_history)
        
        # 7. Add source citations with normalized scores
        sources = []
        seen = set()
        
        # Normalize scores for display (RRF scores are typically small)
        max_score = max(score for _, score in docs_with_scores) if docs_with_scores else 1
        
        for doc, score in docs_with_scores:
            meta = doc.metadata
            subcontractor = meta.get('subcontractor', 'Unknown').strip()
            project_id = meta.get('project_id', meta.get('project_number', 'Unknown'))
            key = (subcontractor, project_id)
            
            if key not in seen:
                seen.add(key)
                # Normalize score to percentage relative to best match
                normalized_score = (score / max_score) * 100 if max_score > 0 else 0
                sources.append(f"• **{subcontractor}** (Project: {project_id}) - {normalized_score:.0f}% relevance")
        
        if sources:
            sources_text = "\n\n---\n📚 **Sources:**\n" + "\n".join(sources[:5])
            msg.content = full_response + sources_text
            await msg.update()
        
        logger.info("Response completed successfully")
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        msg.content = f"❌ An error occurred: {str(e)}"
        await msg.update()


# Chainlit config
if __name__ == "__main__":
    # This block is for reference - run with: chainlit run app.py
    pass
