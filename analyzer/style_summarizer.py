"""
style_summarizer.py - Phi-3 integration via Ollama for style summarization.
Uses only extracted statistics, never raw user text.
"""

import json
import requests
from typing import Dict, Any, Optional


OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "phi3"


def check_ollama_available() -> bool:
    """
    Check if Ollama is running and accessible.
    
    Returns:
        True if Ollama is available, False otherwise.
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def check_phi3_available() -> bool:
    """
    Check if Phi-3 model is pulled and available in Ollama.
    
    Returns:
        True if Phi-3 is available, False otherwise.
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            return False
        
        data = response.json()
        models = data.get("models", [])
        
        # Check for phi3 variants
        for model in models:
            name = model.get("name", "").lower()
            if "phi3" in name or "phi-3" in name:
                return True
        
        return False
    except requests.exceptions.RequestException:
        return False


def get_available_phi3_model() -> Optional[str]:
    """
    Get the exact name of the available Phi-3 model.
    
    Returns:
        Model name string or None if not found.
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            return None
        
        data = response.json()
        models = data.get("models", [])
        
        # Check for phi3 variants, prefer specific versions
        for model in models:
            name = model.get("name", "")
            if "phi3" in name.lower() or "phi-3" in name.lower():
                return name
        
        return None
    except requests.exceptions.RequestException:
        return None


def summarize_style(stats_text: str) -> str:
    """
    Use Phi-3 to summarize writing style based on statistics.
    
    Args:
        stats_text: Formatted statistics string (no raw user text).
    
    Returns:
        Style summary from Phi-3.
    """
    model = get_available_phi3_model()
    if not model:
        raise RuntimeError("Phi-3 model not available in Ollama")
    
    # Construct a focused prompt that only uses statistics
    system_prompt = """You are a writing style analyst. You will receive statistical analysis of writing samples.
Your task is to derive writing style rules from these statistics ONLY.

RULES:
- Base conclusions ONLY on the provided statistics
- Do NOT invent examples or sample text
- Do NOT make assumptions beyond what the data shows
- Be concise and actionable
- Focus on observable patterns

OUTPUT FORMAT (use exactly this structure):
Style rules:
- [rule 1]
- [rule 2]
...

Tone preferences:
- [preference 1]
- [preference 2]
...

Structural preferences:
- [preference 1]
- [preference 2]
...

Avoid:
- [thing to avoid 1]
- [thing to avoid 2]
..."""

    user_prompt = f"""Based on the following writing statistics, derive the writer's style rules.
Only use information present in these statistics. Do not generate examples.

{stats_text}

Provide style rules, tone preferences, structural preferences, and things to avoid."""

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": user_prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,  # Lower temperature for consistency
                    "num_predict": 500,  # Limit output length
                }
            },
            timeout=120  # Longer timeout for model inference
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"Ollama API error: {response.status_code}")
        
        data = response.json()
        return data.get("response", "").strip()
        
    except requests.exceptions.Timeout:
        raise RuntimeError("Phi-3 request timed out. Model may be loading.")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to communicate with Ollama: {e}")


def parse_style_summary(raw_summary: str) -> Dict[str, list]:
    """
    Parse the raw summary from Phi-3 into structured sections.
    
    Args:
        raw_summary: Raw text output from Phi-3.
    
    Returns:
        Dictionary with style_rules, tone_preferences, 
        structural_preferences, and avoid lists.
    """
    result = {
        "style_rules": [],
        "tone_preferences": [],
        "structural_preferences": [],
        "avoid": []
    }
    
    current_section = None
    
    # Section markers
    section_map = {
        "style rules": "style_rules",
        "tone preferences": "tone_preferences",
        "structural preferences": "structural_preferences",
        "avoid": "avoid"
    }
    
    for line in raw_summary.split('\n'):
        line_stripped = line.strip()
        line_lower = line_stripped.lower().rstrip(':')
        
        # Check if this is a section header
        if line_lower in section_map:
            current_section = section_map[line_lower]
            continue
        
        # Check for bullet points
        if line_stripped.startswith(('-', '*', '•')) and current_section:
            # Extract the content after the bullet
            content = line_stripped.lstrip('-*• ').strip()
            if content:
                result[current_section].append(content)
    
    return result
