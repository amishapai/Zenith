#!/usr/bin/env python3
"""
main.py - CLI entry point for the Writing Style Analyzer.

Usage: 
    python main.py train    - Analyze writing samples and save style prompt
    python main.py generate - Generate text using saved style and input.txt

Reads .txt files from writing_samples/ folder, analyzes writing style,
and outputs a structured writing style prompt to the terminal.
"""

import sys
from pathlib import Path

from analyzer.loader import load_text_files, count_text_files, get_writing_samples_path
from analyzer.stats import analyze_texts, format_stats_for_llm
from analyzer.style_summarizer import (
    check_ollama_available,
    check_phi3_available,
    summarize_style,
    parse_style_summary
)
from analyzer.prompt_builder import build_writing_prompt, build_fallback_prompt


# File paths
BASE_DIR = Path(__file__).parent
STYLE_PROMPT_FILE = BASE_DIR / "style_prompt.txt"
INPUT_FILE = BASE_DIR / "input.txt"
OUTPUT_FILE = BASE_DIR / "output.txt"


def save_style_prompt(prompt: str) -> None:
    """Save the writing style prompt to file."""
    with open(STYLE_PROMPT_FILE, "w", encoding="utf-8") as f:
        f.write(prompt)
    print(f"Style prompt saved to: {STYLE_PROMPT_FILE}")


def load_style_prompt() -> str:
    """Load the saved writing style prompt."""
    if not STYLE_PROMPT_FILE.exists():
        return ""
    with open(STYLE_PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_input() -> str:
    """Load the user request from input.txt."""
    if not INPUT_FILE.exists():
        return ""
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def save_output(text: str) -> None:
    """Save generated text to output.txt."""
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Output saved to: {OUTPUT_FILE}")


def train() -> int:
    """
    Analyze writing samples and save the style prompt.
    Replaces any existing style_prompt.txt.
    
    Returns:
        Exit code (0 for success, 1 for error).
    """
    # Check for .txt files
    samples_path = get_writing_samples_path()
    file_count = count_text_files()
    
    if file_count == 0:
        print("=" * 50)
        print("WARNING: No .txt files found")
        print("=" * 50)
        print()
        print(f"Please add .txt files to: {samples_path.absolute()}")
        print()
        print("The analyzer needs text samples to analyze your writing style.")
        print("Add emails, documents, or any text you've written as .txt files.")
        return 1
    
    # Check Ollama availability
    if not check_ollama_available():
        print("=" * 50)
        print("ERROR: Ollama is not running")
        print("=" * 50)
        print()
        print("This tool requires Ollama to be running locally.")
        print()
        print("To start Ollama:")
        print("  1. Install Ollama from: https://ollama.ai")
        print("  2. Run: ollama serve")
        print("  3. Pull Phi-3: ollama pull phi3")
        print("  4. Run this tool again")
        return 1
    
    # Check Phi-3 availability
    if not check_phi3_available():
        print("=" * 50)
        print("ERROR: Phi-3 model not found")
        print("=" * 50)
        print()
        print("Phi-3 is not installed in Ollama.")
        print()
        print("To install Phi-3:")
        print("  ollama pull phi3")
        print()
        print("Then run this tool again.")
        return 1
    
    # Load text files
    print(f"Loading {file_count} text file(s)...")
    texts = load_text_files()
    
    if not texts:
        print("WARNING: All files were empty or unreadable.")
        return 1
    
    # Perform deterministic analysis
    print("Analyzing writing patterns...")
    stats = analyze_texts(texts)
    
    # Format stats for LLM
    stats_text = format_stats_for_llm(stats)
    
    # Get style summary from Phi-3
    print("Generating style summary with Phi-3...")
    user_name = stats.get("user_name", "")
    if user_name:
        print(f"Detected user name: {user_name}")
    
    try:
        raw_summary = summarize_style(stats_text)
        parsed_summary = parse_style_summary(raw_summary)
        final_prompt = build_writing_prompt(parsed_summary, user_name)
    except RuntimeError as e:
        print(f"Warning: Phi-3 error ({e}). Using fallback analysis.")
        final_prompt = build_fallback_prompt(stats)
    
    # Save the style prompt (replaces existing)
    save_style_prompt(final_prompt)
    
    # Output the final prompt
    print()
    print("=" * 50)
    print()
    print(final_prompt)
    print()
    print("=" * 50)
    print()
    print("Training complete! Style prompt saved.")
    print("You can now use 'python main.py generate' to generate text.")
    
    return 0


def generate() -> int:
    """
    Generate text using the saved style prompt and input.txt.
    Output is written to output.txt.
    
    Returns:
        Exit code (0 for success, 1 for error).
    """
    from analyzer.azure_generator import check_azure_config, generate_text
    
    # Check if style prompt exists
    style_prompt = load_style_prompt()
    if not style_prompt:
        print("=" * 50)
        print("ERROR: No style prompt found")
        print("=" * 50)
        print()
        print("You need to train first:")
        print("  python main.py train")
        print()
        print("This will analyze your writing samples and create a style prompt.")
        return 1
    
    # Check Azure configuration
    is_valid, error_msg = check_azure_config()
    if not is_valid:
        print("=" * 50)
        print("ERROR: Azure OpenAI not configured")
        print("=" * 50)
        print()
        print(f"Configuration error: {error_msg}")
        print()
        print("Please check your writing_samples/.env file.")
        return 1
    
    # Load input
    user_request = load_input()
    if not user_request:
        print("=" * 50)
        print("ERROR: No input found")
        print("=" * 50)
        print()
        print(f"Please write your request in: {INPUT_FILE}")
        print()
        print("Example: 'tell the person no' or 'write a thank you email'")
        return 1
    
    print(f"Input: {user_request}")
    print("Generating text in your style...")
    
    try:
        generated_text = generate_text(style_prompt, user_request)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 1
    
    # Save output
    save_output(generated_text)
    
    # Display output
    print()
    print("=" * 50)
    print("GENERATED OUTPUT")
    print("=" * 50)
    print()
    print(generated_text)
    print()
    print("=" * 50)
    print(f"Output saved to: {OUTPUT_FILE}")
    
    return 0


def main() -> int:
    """
    Main entry point - routes to train or generate based on command.
    
    Returns:
        Exit code (0 for success, 1 for error).
    """
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python main.py train    - Analyze writing samples and save style")
        print("  python main.py generate - Generate text using input.txt")
        print()
        print("Workflow:")
        print("  1. Add .txt files to writing_samples/")
        print("  2. Run: python main.py train")
        print("  3. Write your request in input.txt")
        print("  4. Run: python main.py generate")
        print("  5. Check output.txt for the result")
        return 1
    
    command = sys.argv[1].lower()
    
    if command == "train":
        return train()
    elif command == "generate":
        return generate()
    else:
        print(f"Unknown command: {command}")
        print("Use 'train' or 'generate'")
        return 1


if __name__ == "__main__":
    sys.exit(main())
