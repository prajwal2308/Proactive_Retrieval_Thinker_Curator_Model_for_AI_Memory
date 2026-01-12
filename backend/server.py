"""
Thinker-Curator Proactive Memory System
Main server entry point - imports the app from app.main
"""
from app.main import app

# This file is kept for backward compatibility with supervisor
# The actual application is in app/main.py

__all__ = ['app']