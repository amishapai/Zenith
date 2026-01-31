"""
loader.py - Loads and cleans text files from writing_samples/
"""

import os
from pathlib import Path
from typing import List, Optional


def get_writing_samples_path() -> Path:
    """Returns the path to the writing_samples directory."""
    return Path(__file__).parent.parent / "writing_samples"


def load_text_files(directory: Optional[Path] = None) -> List[str]:
    """
    Load all .txt files from the specified directory.
    
    Args:
        directory: Path to directory containing .txt files.
                   Defaults to writing_samples/
    
    Returns:
        List of text content from all valid .txt files.
    """
    if directory is None:
        directory = get_writing_samples_path()
    
    if not directory.exists():
        return []
    
    texts = []
    
    for filepath in sorted(directory.glob("*.txt")):
        if filepath.is_file():
            content = _read_and_clean_file(filepath)
            if content:  # Ignore empty files
                texts.append(content)
    
    return texts


def _read_and_clean_file(filepath: Path) -> str:
    """
    Read a file and perform minimal cleaning.
    
    Args:
        filepath: Path to the text file.
    
    Returns:
        Cleaned text content, or empty string if file is empty/invalid.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
    except (IOError, UnicodeDecodeError):
        # Try with different encoding
        try:
            with open(filepath, "r", encoding="latin-1") as f:
                content = f.read()
        except Exception:
            return ""
    
    # Minimal cleaning - only normalize whitespace, preserve original content
    content = content.strip()
    
    # Normalize line endings
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    
    return content


def count_text_files(directory: Optional[Path] = None) -> int:
    """
    Count the number of .txt files in the directory.
    
    Args:
        directory: Path to directory. Defaults to writing_samples/
    
    Returns:
        Number of .txt files found.
    """
    if directory is None:
        directory = get_writing_samples_path()
    
    if not directory.exists():
        return 0
    
    return len(list(directory.glob("*.txt")))
