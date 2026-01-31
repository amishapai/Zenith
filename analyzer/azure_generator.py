"""
azure_generator.py - Azure OpenAI GPT 5.2-chat integration for text generation.
Uses the saved writing style prompt to generate text in the user's style.
"""

import os
from pathlib import Path
from openai import AzureOpenAI
from dotenv import load_dotenv


def load_azure_config() -> dict:
    """
    Load Azure OpenAI configuration from .env file.
    
    Returns:
        Dictionary with endpoint, api_key, deployment, and api_version.
    """
    # Load from writing_samples/.env
    env_path = Path(__file__).parent.parent / "writing_samples" / ".env"
    load_dotenv(env_path)
    
    return {
        "endpoint": os.getenv("AZURE_OPENAI_ENDPOINT_ERROR"),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY_ERROR"),
        "deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT_ERROR"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION_ERROR"),
    }


def check_azure_config() -> tuple[bool, str]:
    """
    Check if Azure OpenAI is properly configured.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    config = load_azure_config()
    
    if not config["endpoint"]:
        return False, "AZURE_OPENAI_ENDPOINT_ERROR not set in .env"
    if not config["api_key"]:
        return False, "AZURE_OPENAI_API_KEY_ERROR not set in .env"
    if not config["deployment"]:
        return False, "AZURE_OPENAI_DEPLOYMENT_ERROR not set in .env"
    if not config["api_version"]:
        return False, "AZURE_OPENAI_API_VERSION_ERROR not set in .env"
    
    return True, ""


def get_azure_client() -> AzureOpenAI:
    """
    Create and return an Azure OpenAI client.
    
    Returns:
        Configured AzureOpenAI client.
    """
    config = load_azure_config()
    
    return AzureOpenAI(
        azure_endpoint=config["endpoint"],
        api_key=config["api_key"],
        api_version=config["api_version"],
    )


def generate_text(style_prompt: str, user_request: str) -> str:
    """
    Generate text using Azure OpenAI GPT 5.2-chat in the user's writing style.
    
    Args:
        style_prompt: The saved writing style prompt.
        user_request: What the user wants to write (e.g., "tell the person no").
    
    Returns:
        Generated text in the user's style.
    """
    config = load_azure_config()
    client = get_azure_client()
    
    # Build the system message with the writing style
    system_message = f"""You are a writing assistant. Your task is to write a COMPLETE email or message EXACTLY in the user's personal writing style.

{style_prompt}

CRITICAL RULES:
1. ALWAYS include the greeting at the start (e.g., "Hey," or "Hi,")
2. ALWAYS include the sign-off at the end with the EXACT name shown in the style prompt (e.g., "Regards," followed by the name on a new line)
3. NEVER use placeholders like [Name], [Your Name], [Recipient], etc. - use the actual name from the style prompt
4. Write a COMPLETE message with greeting, body, and sign-off
5. Match the tone, formality, and structure exactly as described
6. Do not add explanations or meta-commentary
7. Output ONLY the email/message content, nothing else
8. Do not use phrases like "Here's..." or "Sure, here's..."
9. Start directly with the greeting"""

    # User message is the request
    user_message = f"Write a complete email/message for: {user_request}"

    try:
        response = client.chat.completions.create(
            model=config["deployment"],
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ],
            max_completion_tokens=1000,
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        raise RuntimeError(f"Azure OpenAI API error: {e}")
