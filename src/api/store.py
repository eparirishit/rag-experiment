"""
In-memory Store implementation for ChatKit.
Provides thread and item persistence for the ChatKit server.
"""
from typing import Any
from chatkit.store import Store, default_generate_id, NotFoundError
from chatkit.types import ThreadMetadata, ThreadItem, Page, Attachment


class InMemoryStore(Store[Any]):
    """
    Simple in-memory store for ChatKit threads and items.
    Data is lost on server restart - suitable for development.
    """
    
    def __init__(self):
        self._threads: dict[str, ThreadMetadata] = {}
        self._items: dict[str, dict[str, ThreadItem]] = {}  # thread_id -> {item_id -> item}
        self._attachments: dict[str, Attachment] = {}
    
    async def load_thread(self, thread_id: str, context: Any) -> ThreadMetadata:
        from datetime import datetime
        if thread_id not in self._threads:
            # Auto-create thread if it doesn't exist (handles cached IDs from previous sessions)
            now = datetime.utcnow().isoformat() + "Z"
            new_thread = ThreadMetadata(id=thread_id, created_at=now)
            self._threads[thread_id] = new_thread
            self._items[thread_id] = {}
        return self._threads[thread_id]
    
    async def save_thread(self, thread: ThreadMetadata, context: Any) -> None:
        self._threads[thread.id] = thread
        if thread.id not in self._items:
            self._items[thread.id] = {}
    
    async def load_thread_items(
        self,
        thread_id: str,
        after: str | None,
        limit: int,
        order: str,
        context: Any,
    ) -> Page[ThreadItem]:
        if thread_id not in self._items:
            return Page(data=[], has_more=False)
        
        items = list(self._items[thread_id].values())
        
        # Sort by created_at if available
        if order == "desc":
            items.reverse()
        
        # Apply pagination
        if after:
            try:
                idx = next(i for i, item in enumerate(items) if item.id == after)
                items = items[idx + 1:]
            except StopIteration:
                pass
        
        has_more = len(items) > limit
        items = items[:limit]
        
        return Page(data=items, has_more=has_more)
    
    async def save_attachment(self, attachment: Attachment, context: Any) -> None:
        self._attachments[attachment.id] = attachment
    
    async def load_attachment(self, attachment_id: str, context: Any) -> Attachment:
        if attachment_id not in self._attachments:
            raise NotFoundError(f"Attachment {attachment_id} not found")
        return self._attachments[attachment_id]
    
    async def delete_attachment(self, attachment_id: str, context: Any) -> None:
        self._attachments.pop(attachment_id, None)
    
    async def load_threads(
        self,
        limit: int,
        after: str | None,
        order: str,
        context: Any,
    ) -> Page[ThreadMetadata]:
        threads = list(self._threads.values())
        
        if order == "desc":
            threads.reverse()
        
        if after:
            try:
                idx = next(i for i, t in enumerate(threads) if t.id == after)
                threads = threads[idx + 1:]
            except StopIteration:
                pass
        
        has_more = len(threads) > limit
        threads = threads[:limit]
        
        return Page(data=threads, has_more=has_more)
    
    async def add_thread_item(
        self, thread_id: str, item: ThreadItem, context: Any
    ) -> None:
        if thread_id not in self._items:
            self._items[thread_id] = {}
        self._items[thread_id][item.id] = item
    
    async def save_item(
        self, thread_id: str, item: ThreadItem, context: Any
    ) -> None:
        if thread_id not in self._items:
            self._items[thread_id] = {}
        self._items[thread_id][item.id] = item
    
    async def load_item(
        self, thread_id: str, item_id: str, context: Any
    ) -> ThreadItem:
        if thread_id not in self._items or item_id not in self._items[thread_id]:
            raise NotFoundError(f"Item {item_id} not found in thread {thread_id}")
        return self._items[thread_id][item_id]
    
    async def delete_thread(self, thread_id: str, context: Any) -> None:
        self._threads.pop(thread_id, None)
        self._items.pop(thread_id, None)
    
    async def delete_thread_item(
        self, thread_id: str, item_id: str, context: Any
    ) -> None:
        if thread_id in self._items:
            self._items[thread_id].pop(item_id, None)
