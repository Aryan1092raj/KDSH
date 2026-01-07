"""
Ingestion Module
Handles reading of novels and backstories as immutable streams.
"""

from .novel_reader import read_novels
from .backstory_reader import read_backstories

__all__ = ['read_novels', 'read_backstories']
