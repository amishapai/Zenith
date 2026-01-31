"""
prompt_builder.py - Builds the final writing style prompt for output.
"""

from typing import Dict, List, Optional


def build_writing_prompt(parsed_summary: Dict[str, List[str]], user_name: str = "") -> str:
    """
    Build the final formatted writing style prompt.
    
    Args:
        parsed_summary: Dictionary with style_rules, tone_preferences,
                        structural_preferences, and avoid lists.
        user_name: The user's name extracted from writing samples.
    
    Returns:
        Formatted prompt string ready for terminal output.
    """
    lines = [
        "WRITING STYLE PROMPT",
        "--------------------",
        "",
        "Write as the user.",
        ""
    ]
    
    # Add user name if available
    if user_name:
        lines.append(f"User's name: {user_name}")
        lines.append(f"IMPORTANT: When signing off, use the actual name \"{user_name}\" - never use placeholders like [Name], [Your Name], or similar.")
        lines.append("")
    
    # Style rules section
    lines.append("Style rules:")
    style_rules = parsed_summary.get("style_rules", [])
    if style_rules:
        for rule in style_rules:
            lines.append(f"- {rule}")
    else:
        lines.append("- No specific style rules identified")
    
    lines.append("")
    
    # Tone preferences section
    lines.append("Tone preferences:")
    tone_prefs = parsed_summary.get("tone_preferences", [])
    if tone_prefs:
        for pref in tone_prefs:
            lines.append(f"- {pref}")
    else:
        lines.append("- No specific tone preferences identified")
    
    lines.append("")
    
    # Structural preferences section
    lines.append("Structural preferences:")
    struct_prefs = parsed_summary.get("structural_preferences", [])
    if struct_prefs:
        for pref in struct_prefs:
            lines.append(f"- {pref}")
    else:
        lines.append("- No specific structural preferences identified")
    
    lines.append("")
    
    # Avoid section
    lines.append("Avoid:")
    avoid_list = parsed_summary.get("avoid", [])
    if avoid_list:
        for item in avoid_list:
            lines.append(f"- {item}")
    else:
        lines.append("- No specific items to avoid identified")
    
    return '\n'.join(lines)


def build_fallback_prompt(stats: Dict) -> str:
    """
    Build a fallback prompt using only deterministic statistics
    when Phi-3 fails or is unavailable.
    
    Args:
        stats: Statistics dictionary from stats.py
    
    Returns:
        Formatted prompt string.
    """
    lines = [
        "WRITING STYLE PROMPT",
        "--------------------",
        "",
        "Write as the user.",
        ""
    ]
    
    # Add user name if available
    user_name = stats.get("user_name", "")
    if user_name:
        lines.append(f"User's name: {user_name}")
        lines.append(f"IMPORTANT: When signing off, use the actual name \"{user_name}\" - never use placeholders like [Name], [Your Name], or similar.")
        lines.append("")
    
    # Derive style rules from stats
    lines.append("Style rules:")
    
    # Sentence length
    avg_sent = stats.get("avg_sentence_length_words", 0)
    if avg_sent > 20:
        lines.append("- Use longer, detailed sentences")
    elif avg_sent < 10:
        lines.append("- Use short, concise sentences")
    else:
        lines.append("- Use medium-length sentences")
    
    # Contractions
    contractions = stats.get("contraction_usage", "none")
    if contractions in ["heavy", "moderate"]:
        lines.append("- Use contractions naturally")
    elif contractions == "none":
        lines.append("- Avoid contractions")
    
    # First person
    first_person = stats.get("first_person_frequency", "none")
    if first_person in ["heavy", "moderate"]:
        lines.append("- Write in first person frequently")
    
    # Questions
    question_freq = stats.get("question_frequency_per_100", 0)
    if question_freq > 10:
        lines.append("- Include rhetorical or direct questions")
    
    lines.append("")
    
    # Tone preferences
    lines.append("Tone preferences:")
    
    formality = stats.get("formality_estimate", "medium")
    if formality == "high":
        lines.append("- Maintain formal, professional tone")
    elif formality == "low":
        lines.append("- Use casual, conversational tone")
    else:
        lines.append("- Balance between formal and casual")
    
    # Exclamations
    exclaim_freq = stats.get("exclamation_frequency_per_100", 0)
    if exclaim_freq > 10:
        lines.append("- Express enthusiasm with exclamation marks")
    elif exclaim_freq < 2:
        lines.append("- Minimal use of exclamation marks")
    
    # Emoji
    emoji_freq = stats.get("emoji_frequency_per_100", 0)
    if emoji_freq > 0:
        lines.append("- Include occasional emojis")
    
    lines.append("")
    
    # Structural preferences
    lines.append("Structural preferences:")
    
    # Paragraphs
    avg_para = stats.get("avg_paragraph_length_sentences", 0)
    if avg_para > 5:
        lines.append("- Use longer paragraphs")
    elif avg_para < 3:
        lines.append("- Use short paragraphs")
    
    # Lists
    if stats.get("uses_bullet_lists", False):
        lines.append("- Use bullet lists for organization")
    if stats.get("uses_numbered_lists", False):
        lines.append("- Use numbered lists for sequences")
    
    # Greetings
    if stats.get("uses_greetings", False):
        greetings = stats.get("common_greetings", [])
        if greetings:
            lines.append(f"- Start with greeting (common: {', '.join(greetings)})")
    
    # Sign-offs
    if stats.get("uses_signoffs", False):
        signoffs = stats.get("common_signoffs", [])
        if signoffs:
            lines.append(f"- End with sign-off (common: {', '.join(signoffs)})")
    
    lines.append("")
    
    # Avoid section
    lines.append("Avoid:")
    
    if formality == "high":
        lines.append("- Slang or overly casual language")
    elif formality == "low":
        lines.append("- Overly formal or stiff language")
    
    if contractions == "none":
        lines.append("- Contractions")
    
    if emoji_freq == 0:
        lines.append("- Emojis")
    
    if exclaim_freq < 2:
        lines.append("- Excessive exclamation marks")
    
    return '\n'.join(lines)
