"""
FastAPI backend for Inclusion Agent using ChatKit.
Uses ChromaDB for retrieval and OpenAI for generation.
Run with: uv run uvicorn src.api.server:app --reload --port 8000
"""
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from chatkit.server import ChatKitServer
from chatkit.types import (
    ThreadMetadata,
    UserMessageItem,
    AssistantMessageItem,
    AssistantMessageContent,
    ThreadItemDoneEvent,
)
from src.api.store import InMemoryStore
from src.generation.chain import ConstructionRAG
from src.logging_config import setup_logging, get_logger
from src.config import setup_langsmith

# Initialize logging and LangSmith at startup
setup_logging(log_level="DEBUG", log_to_file=True)
setup_langsmith()  # Enable LangSmith tracing for observability
logger = get_logger(__name__)

app = FastAPI(title="Inclusion Agent ChatKit API")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize store and RAG chain
store = InMemoryStore()
rag = ConstructionRAG()


class ConstructionRAGServer(ChatKitServer):
    """
    ChatKit server with Inclusion Agent.
    Uses ChromaDB for retrieval and OpenAI for generation.
    """
    
    def __init__(self):
        super().__init__(store=store)
        logger.info("ConstructionRAGServer initialized with ChromaDB + OpenAI")
    
    async def respond(
        self,
        thread: ThreadMetadata,
        input_user_message: UserMessageItem | None,
        context: dict,
    ) -> AsyncIterator:
        """Generate response using RAG (ChromaDB + OpenAI)."""
        import uuid
        from datetime import datetime
        
        now = datetime.utcnow().isoformat() + "Z"
        
        if not input_user_message:
            yield ThreadItemDoneEvent(
                type="thread.item.done",
                item=AssistantMessageItem(
                    id=f"msg_{uuid.uuid4().hex[:8]}",
                    thread_id=thread.id,
                    created_at=now,
                    type="assistant_message",
                    content=[AssistantMessageContent(type="output_text", text="I didn't receive a message.", annotations=[])]
                )
            )
            return
        
        # Extract message text
        message_text = ""
        if hasattr(input_user_message, 'content'):
            for part in input_user_message.content:
                if hasattr(part, 'text'):
                    message_text = part.text
                    break
        
        logger.info(f"Processing message with RAG: {message_text}")
        
        try:
            # Use the RAG chain to generate response with ChromaDB retrieval
            response_chunks = []
            for chunk in rag.generate_response(message_text, show_sources=True):
                response_chunks.append(chunk)
            
            response_text = "".join(response_chunks)
            
            yield ThreadItemDoneEvent(
                type="thread.item.done",
                item=AssistantMessageItem(
                    id=f"msg_{uuid.uuid4().hex[:8]}",
                    thread_id=thread.id,
                    created_at=now,
                    type="assistant_message",
                    content=[AssistantMessageContent(type="output_text", text=response_text, annotations=[])]
                )
            )
            
        except Exception as e:
            logger.error(f"Error running RAG: {e}", exc_info=True)
            yield ThreadItemDoneEvent(
                type="thread.item.done",
                item=AssistantMessageItem(
                    id=f"msg_error_{uuid.uuid4().hex[:8]}",
                    thread_id=thread.id,
                    created_at=now,
                    type="assistant_message",
                    content=[AssistantMessageContent(type="output_text", text=f"Error: {str(e)}", annotations=[])]
                )
            )


# Create server instance
chatkit_server = ConstructionRAGServer()


@app.post("/chatkit")
async def chatkit_endpoint(request: Request):
    """Main ChatKit endpoint for handling chat messages."""
    from chatkit.server import StreamingResult, NonStreamingResult
    
    body = await request.body()
    result = await chatkit_server.process(body, {"request": request})
    
    if isinstance(result, StreamingResult):
        # Streaming response
        async def generate():
            async for event in result:
                yield event
        return StreamingResponse(generate(), media_type="text/event-stream")
    else:
        # Non-streaming response - return JSON bytes
        from fastapi.responses import Response
        return Response(content=result.json, media_type="application/json")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        store = rag.vector_manager.get_store()
        count = store._collection.count()
        return {
            "status": "healthy", 
            "service": "construction-rag-chatkit",
            "chromadb": {
                "collection": rag.vector_manager.get_store()._collection.name,
                "document_count": count
            }
        }
    except Exception as e:
        return {"status": "healthy", "service": "construction-rag-chatkit", "error": str(e)}
