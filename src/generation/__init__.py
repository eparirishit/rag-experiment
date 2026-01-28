"""
Generation Module - LLM Chains and Prompts

Classes:
    ConstructionRAG: Main RAG chain for question answering
    
Prompts (in prompts.py):
    CONSTRUCTION_PROMPT: Basic RAG prompt
    CHAT_PROMPT: Prompt with conversation history
    FILTER_EXTRACTION_PROMPT: Query analysis prompt
"""
# Lazy imports to avoid circular dependencies
# Use: from src.generation.chain import ConstructionRAG
# Use: from src.generation.prompts import CONSTRUCTION_PROMPT, CHAT_PROMPT, FILTER_EXTRACTION_PROMPT

__all__ = [
    'ConstructionRAG', 
    'CONSTRUCTION_PROMPT', 
    'CHAT_PROMPT', 
    'FILTER_EXTRACTION_PROMPT'
]
