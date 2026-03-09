"""
API module for the Inclusion Agent application.
Contains FastAPI server and ChatKit integration.
"""
from .server import app, chatkit_server

__all__ = ['app', 'chatkit_server']
