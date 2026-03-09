"""Metadata utility functions."""
from typing import Dict, Any


def get_project_id(metadata: Dict[str, Any]) -> str:
    """
    Extract project ID from metadata with fallback logic.
    
    Tries 'project_id' first, then 'project_number', defaults to 'Unknown'.
    """
    return metadata.get('project_id', metadata.get('project_number', 'Unknown'))
