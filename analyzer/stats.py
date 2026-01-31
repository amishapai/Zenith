"""
stats.py - Deterministic statistical analysis of writing samples.
Extracts observable signals only, no AI/ML involved.
"""

import re
from typing import List, Dict, Any
from collections import Counter


# Common greetings and sign-offs for detection
COMMON_GREETINGS = [
    "hi", "hello", "hey", "dear", "good morning", "good afternoon", 
    "good evening", "greetings", "howdy", "hiya"
]

COMMON_SIGNOFFS = [
    "thanks", "thank you", "regards", "best", "cheers", "sincerely",
    "best regards", "kind regards", "warm regards", "yours truly",
    "take care", "all the best", "yours sincerely", "respectfully",
    "cordially", "with gratitude", "many thanks"
]

# Emoji pattern (basic Unicode emoji ranges)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"  # dingbats
    "\U000024C2-\U0001F251"
    "]+", 
    flags=re.UNICODE
)


def analyze_texts(texts: List[str]) -> Dict[str, Any]:
    """
    Perform deterministic analysis on all writing samples.
    
    Args:
        texts: List of text content from all files.
    
    Returns:
        Aggregated statistics dictionary.
    """
    if not texts:
        return {}
    
    # Aggregate all analysis
    all_sentences = []
    all_paragraphs = []
    all_words = []
    
    total_exclamations = 0
    total_questions = 0
    total_emojis = 0
    total_bullets = 0
    total_numbered = 0
    
    greeting_counts = Counter()
    signoff_counts = Counter()
    name_counts = Counter()
    
    greeting_found = False
    signoff_found = False
    
    for text in texts:
        # Extract sentences
        sentences = _extract_sentences(text)
        all_sentences.extend(sentences)
        
        # Extract paragraphs
        paragraphs = _extract_paragraphs(text)
        all_paragraphs.extend(paragraphs)
        
        # Extract words
        words = _extract_words(text)
        all_words.extend(words)
        
        # Count punctuation
        total_exclamations += text.count("!")
        total_questions += text.count("?")
        
        # Count emojis
        total_emojis += len(EMOJI_PATTERN.findall(text))
        
        # Count list usage
        bullets, numbered = _count_list_items(text)
        total_bullets += bullets
        total_numbered += numbered
        
        # Detect greetings
        detected_greeting = _detect_greeting(text)
        if detected_greeting:
            greeting_found = True
            greeting_counts[detected_greeting] += 1
        
        # Detect sign-offs
        detected_signoff = _detect_signoff(text)
        if detected_signoff:
            signoff_found = True
            signoff_counts[detected_signoff] += 1
        
        # Extract name from sign-off
        detected_name = _extract_name_from_signoff(text)
        if detected_name:
            name_counts[detected_name] += 1
    
    # Calculate averages
    avg_sentence_length = _safe_avg([len(_extract_words(s)) for s in all_sentences])
    avg_paragraph_length = _safe_avg([len(_extract_sentences(p)) for p in all_paragraphs])
    avg_word_length = _safe_avg([len(w) for w in all_words])
    
    total_sentences = len(all_sentences)
    total_words = len(all_words)
    
    # Calculate frequencies (per 100 sentences for readability)
    exclamation_freq = _frequency_per_100(total_exclamations, total_sentences)
    question_freq = _frequency_per_100(total_questions, total_sentences)
    emoji_freq = _frequency_per_100(total_emojis, total_sentences)
    
    # Formality estimation
    formality = _estimate_formality(
        texts, avg_sentence_length, exclamation_freq, 
        emoji_freq, greeting_counts, signoff_counts
    )
    
    # Get most common greetings/signoffs
    common_greetings = [g for g, _ in greeting_counts.most_common(3)] if greeting_counts else []
    common_signoffs = [s for s, _ in signoff_counts.most_common(3)] if signoff_counts else []
    
    # Get the most common name used in sign-offs
    user_name = name_counts.most_common(1)[0][0] if name_counts else ""
    
    return {
        "file_count": len(texts),
        "total_words": total_words,
        "total_sentences": total_sentences,
        "total_paragraphs": len(all_paragraphs),
        "avg_sentence_length_words": round(avg_sentence_length, 1),
        "avg_paragraph_length_sentences": round(avg_paragraph_length, 1),
        "avg_word_length_chars": round(avg_word_length, 1),
        "exclamation_frequency_per_100": round(exclamation_freq, 1),
        "question_frequency_per_100": round(question_freq, 1),
        "emoji_frequency_per_100": round(emoji_freq, 1),
        "uses_greetings": greeting_found,
        "common_greetings": common_greetings,
        "uses_signoffs": signoff_found,
        "common_signoffs": common_signoffs,
        "user_name": user_name,
        "uses_bullet_lists": total_bullets > 0,
        "bullet_list_count": total_bullets,
        "uses_numbered_lists": total_numbered > 0,
        "numbered_list_count": total_numbered,
        "formality_estimate": formality,
        "contraction_usage": _detect_contractions(texts),
        "first_person_frequency": _detect_first_person(texts, total_words),
    }


def _extract_sentences(text: str) -> List[str]:
    """Extract sentences from text."""
    # Split on sentence-ending punctuation
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]


def _extract_paragraphs(text: str) -> List[str]:
    """Extract paragraphs from text."""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def _extract_words(text: str) -> List[str]:
    """Extract words from text."""
    words = re.findall(r'\b[a-zA-Z\']+\b', text)
    return [w for w in words if len(w) > 0]


def _count_list_items(text: str) -> tuple:
    """Count bullet and numbered list items."""
    bullet_pattern = re.compile(r'^\s*[-*•]\s+', re.MULTILINE)
    numbered_pattern = re.compile(r'^\s*\d+[.)]\s+', re.MULTILINE)
    
    bullets = len(bullet_pattern.findall(text))
    numbered = len(numbered_pattern.findall(text))
    
    return bullets, numbered


def _detect_greeting(text: str) -> str:
    """Detect if text starts with a greeting."""
    first_line = text.split('\n')[0].lower().strip()
    
    for greeting in COMMON_GREETINGS:
        if first_line.startswith(greeting):
            return greeting
        # Also check with punctuation
        if re.match(rf'^{re.escape(greeting)}[\s,!]', first_line):
            return greeting
    
    return ""


def _detect_signoff(text: str) -> str:
    """Detect if text ends with a sign-off."""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return ""
    
    # Check last few lines
    last_lines = ' '.join(lines[-3:]).lower()
    
    for signoff in COMMON_SIGNOFFS:
        if signoff in last_lines:
            return signoff
    
    return ""


def _extract_name_from_signoff(text: str) -> str:
    """
    Extract the user's name from the end of the text.
    Looks for patterns like:
    - "Thanks,\nName"
    - "Regards,\nName"
    - "—Name" or "-Name"
    - Just "Name" on the last line after a sign-off
    """
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return ""
    
    # Get last few lines
    last_lines = lines[-3:] if len(lines) >= 3 else lines
    
    # Pattern 1: Check for em-dash or dash followed by name (e.g., "—Apala" or "-JW")
    for line in reversed(last_lines):
        # Match em-dash, en-dash, or regular dash followed by name
        dash_match = re.match(r'^[—–\-]\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*$', line)
        if dash_match:
            return dash_match.group(1)
    
    # Pattern 2: Check if last line is just a name (capitalized word, not a sign-off)
    last_line = last_lines[-1]
    last_line_lower = last_line.lower().rstrip(',.')
    
    # Skip if the last line is a common sign-off word
    if last_line_lower in COMMON_SIGNOFFS:
        return ""
    
    # Check if it looks like a name (starts with capital, is short)
    name_match = re.match(r'^([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*$', last_line)
    if name_match:
        potential_name = name_match.group(1)
        # Make sure it's not a common word
        common_words = {"the", "and", "but", "for", "not", "you", "all", "can", "her", 
                        "was", "one", "our", "out", "let", "address", "please", "hope"}
        if potential_name.lower() not in common_words:
            return potential_name
    
    # Pattern 3: Check for "Sign-off,\nName" pattern
    if len(last_lines) >= 2:
        second_last = last_lines[-2].lower().rstrip(',')
        if second_last in COMMON_SIGNOFFS:
            name_match = re.match(r'^([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*$', last_line)
            if name_match:
                return name_match.group(1)
    
    return ""


def _safe_avg(values: List[float]) -> float:
    """Calculate average, returning 0 if empty."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def _frequency_per_100(count: int, total: int) -> float:
    """Calculate frequency per 100 units."""
    if total == 0:
        return 0.0
    return (count / total) * 100


def _estimate_formality(
    texts: List[str], 
    avg_sentence_length: float,
    exclamation_freq: float,
    emoji_freq: float,
    greeting_counts: Counter,
    signoff_counts: Counter
) -> str:
    """
    Estimate formality level based on observable signals.
    Returns: 'low', 'medium', or 'high'
    """
    formality_score = 0
    
    # Longer sentences suggest higher formality
    if avg_sentence_length > 20:
        formality_score += 2
    elif avg_sentence_length > 12:
        formality_score += 1
    
    # High exclamation usage suggests lower formality
    if exclamation_freq > 15:
        formality_score -= 2
    elif exclamation_freq > 5:
        formality_score -= 1
    
    # Emoji usage suggests lower formality
    if emoji_freq > 5:
        formality_score -= 2
    elif emoji_freq > 0:
        formality_score -= 1
    
    # Formal greetings
    formal_greetings = {"dear", "good morning", "good afternoon", "good evening"}
    informal_greetings = {"hi", "hey", "hiya", "howdy"}
    
    for greeting in greeting_counts:
        if greeting in formal_greetings:
            formality_score += 1
        elif greeting in informal_greetings:
            formality_score -= 1
    
    # Formal sign-offs
    formal_signoffs = {"sincerely", "regards", "best regards", "kind regards", 
                       "respectfully", "yours truly", "yours sincerely"}
    informal_signoffs = {"cheers", "thanks", "take care"}
    
    for signoff in signoff_counts:
        if signoff in formal_signoffs:
            formality_score += 1
        elif signoff in informal_signoffs:
            formality_score -= 1
    
    # Check for contractions (informal indicator)
    full_text = ' '.join(texts).lower()
    contractions = ["don't", "won't", "can't", "i'm", "you're", "we're", 
                    "they're", "isn't", "aren't", "wasn't", "weren't"]
    contraction_count = sum(full_text.count(c) for c in contractions)
    
    if contraction_count > 10:
        formality_score -= 2
    elif contraction_count > 3:
        formality_score -= 1
    
    # Determine level
    if formality_score >= 2:
        return "high"
    elif formality_score <= -2:
        return "low"
    else:
        return "medium"


def _detect_contractions(texts: List[str]) -> str:
    """Detect contraction usage level."""
    full_text = ' '.join(texts).lower()
    words = _extract_words(full_text)
    
    if not words:
        return "none"
    
    contractions = ["don't", "won't", "can't", "i'm", "you're", "we're", 
                    "they're", "isn't", "aren't", "wasn't", "weren't",
                    "haven't", "hasn't", "hadn't", "couldn't", "wouldn't",
                    "shouldn't", "it's", "that's", "there's", "here's",
                    "what's", "who's", "let's", "i've", "you've", "we've",
                    "they've", "i'd", "you'd", "he'd", "she'd", "we'd", "they'd",
                    "i'll", "you'll", "he'll", "she'll", "we'll", "they'll"]
    
    contraction_count = sum(full_text.count(c) for c in contractions)
    frequency = (contraction_count / len(words)) * 100
    
    if frequency > 5:
        return "heavy"
    elif frequency > 1:
        return "moderate"
    elif frequency > 0:
        return "light"
    else:
        return "none"


def _detect_first_person(texts: List[str], total_words: int) -> str:
    """Detect first-person pronoun usage."""
    if total_words == 0:
        return "none"
    
    full_text = ' '.join(texts).lower()
    
    first_person = ["i ", "i'm", "i've", "i'd", "i'll", "me ", "my ", "mine ",
                    "myself", "we ", "we're", "we've", "we'd", "we'll", 
                    "us ", "our ", "ours ", "ourselves"]
    
    count = sum(full_text.count(fp) for fp in first_person)
    frequency = (count / total_words) * 100
    
    if frequency > 8:
        return "heavy"
    elif frequency > 3:
        return "moderate"
    elif frequency > 0:
        return "light"
    else:
        return "none"


def format_stats_for_llm(stats: Dict[str, Any]) -> str:
    """
    Format statistics into a clean string for the LLM.
    
    Args:
        stats: Statistics dictionary from analyze_texts()
    
    Returns:
        Formatted string representation.
    """
    if not stats:
        return "No statistics available."
    
    lines = [
        "WRITING SAMPLE STATISTICS",
        "=========================",
        "",
        f"Sample size: {stats['file_count']} files, {stats['total_words']} words, {stats['total_sentences']} sentences",
        "",
        "SENTENCE & PARAGRAPH STRUCTURE:",
        f"- Average sentence length: {stats['avg_sentence_length_words']} words",
        f"- Average paragraph length: {stats['avg_paragraph_length_sentences']} sentences",
        f"- Average word length: {stats['avg_word_length_chars']} characters",
        "",
        "PUNCTUATION & SYMBOLS:",
        f"- Exclamation marks: {stats['exclamation_frequency_per_100']} per 100 sentences",
        f"- Question marks: {stats['question_frequency_per_100']} per 100 sentences",
        f"- Emoji usage: {stats['emoji_frequency_per_100']} per 100 sentences",
        "",
        "GREETINGS & SIGN-OFFS:",
        f"- Uses greetings: {'Yes' if stats['uses_greetings'] else 'No'}",
    ]
    
    if stats['common_greetings']:
        lines.append(f"- Common greetings: {', '.join(stats['common_greetings'])}")
    
    lines.append(f"- Uses sign-offs: {'Yes' if stats['uses_signoffs'] else 'No'}")
    
    if stats['common_signoffs']:
        lines.append(f"- Common sign-offs: {', '.join(stats['common_signoffs'])}")
    
    lines.extend([
        "",
        "LIST USAGE:",
        f"- Bullet lists: {'Yes' if stats['uses_bullet_lists'] else 'No'} ({stats['bullet_list_count']} items)",
        f"- Numbered lists: {'Yes' if stats['uses_numbered_lists'] else 'No'} ({stats['numbered_list_count']} items)",
        "",
        "TONE INDICATORS:",
        f"- Formality level: {stats['formality_estimate']}",
        f"- Contraction usage: {stats['contraction_usage']}",
        f"- First-person usage: {stats['first_person_frequency']}",
    ])
    
    return '\n'.join(lines)
