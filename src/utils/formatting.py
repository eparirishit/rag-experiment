"""Formatting utilities for context preparation and source display."""
from typing import List, Tuple
from langchain_core.documents import Document


def format_context_for_llm(docs_with_scores: List[Tuple[Document, float]]) -> str:
    """
    Format retrieved documents into context string for LLM.
    
    Args:
        docs_with_scores: List of (document, score) tuples
        
    Returns:
        Formatted context string with document headers
    """
    context_parts = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        meta = doc.metadata
        header = (
            f"[Document {i}]\n"
            f"Project: {meta.get('project_id', 'N/A')} | "
            f"Subcontractor: {meta.get('subcontractor', 'N/A').strip()}\n"
        )
        context_parts.append(header + doc.page_content)
    
    return "\n\n---\n\n".join(context_parts)


def deduplicate_sources(
    docs_with_scores: List[Tuple[Document, float]], 
    max_sources: int = 5
) -> List[str]:
    """
    Deduplicate and format sources for display.
    
    Deduplicates by (subcontractor, project_id) and normalizes scores
    to percentage relative to best match.
    
    Args:
        docs_with_scores: List of (document, score) tuples
        max_sources: Maximum number of sources to return
        
    Returns:
        List of formatted source strings
    """
    sources = []
    seen = set()
    
    max_score = max(score for _, score in docs_with_scores) if docs_with_scores else 1
    
    for doc, score in docs_with_scores:
        meta = doc.metadata
        subcontractor = meta.get('subcontractor', 'Unknown').strip()
        project_id = meta.get('project_id', meta.get('project_number', 'Unknown'))
        key = (subcontractor, project_id)
        
        if key not in seen:
            seen.add(key)
            normalized_score = (score / max_score) * 100 if max_score > 0 else 0
            sources.append(
                f"• **{subcontractor}** (Project: {project_id}) - {normalized_score:.0f}% relevance"
            )
            
            if len(sources) >= max_sources:
                break
    
    return sources
