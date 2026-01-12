"""Utility functions for detecting factual content in text"""
import re
from typing import Tuple

def detect_factual_content(text: str) -> Tuple[bool, float]:
    """Detect if text contains factual information that should be preserved
    
    Returns:
        Tuple of (has_factual_content: bool, boost_score: float)
    """
    if not text:
        return False, 0.0
    
    text_lower = text.lower()
    boost = 0.0
    indicators = []
    
    # 1. Temporal references (dates, times, "yesterday", "last week")
    temporal_patterns = [
        r'\b(yesterday|today|tomorrow|last week|next week|this week|last month|next month)\b',
        r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b',
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # Dates like 5/12/2023
        r'\b\d{4}\b',  # Years
        r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
    ]
    temporal_matches = sum(1 for pattern in temporal_patterns if re.search(pattern, text_lower))
    if temporal_matches > 0:
        boost += 0.15
        indicators.append("temporal")
    
    # 2. Action verbs (events, activities)
    action_verbs = ['went', 'did', 'saw', 'met', 'attended', 'visited', 'started', 'finished', 
                   'completed', 'bought', 'sold', 'created', 'made', 'told', 'said', 'asked']
    action_count = sum(1 for verb in action_verbs if verb in text_lower)
    if action_count > 0:
        boost += min(0.10, action_count * 0.05)
        indicators.append("actions")
    
    # 3. Proper nouns (people, places, organizations) - capitalized words
    proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', text)
    if len(proper_nouns) >= 2:
        boost += 0.10
        indicators.append("proper_nouns")
    
    # 4. Numbers and quantities
    numbers = re.findall(r'\b\d+\b', text)
    if len(numbers) > 0:
        boost += min(0.05, len(numbers) * 0.02)
        indicators.append("numbers")
    
    # 5. Questions (for context preservation)
    if text.strip().endswith('?'):
        boost += 0.05
        indicators.append("question")
    
    # 6. Specific factual patterns
    factual_patterns = [
        r'\b(name is|my name|i am|i\'m)\b',  # Personal info
        r'\b(live in|from|born in|work at)\b',  # Location/employment
        r'\b(like|prefer|favorite|love|hate)\b',  # Preferences
    ]
    if any(re.search(pattern, text_lower) for pattern in factual_patterns):
        boost += 0.08
        indicators.append("personal_info")
    
    # Cap boost at 0.3 (30%)
    boost = min(boost, 0.3)
    has_factual = boost >= 0.1  # Consider factual if boost >= 10%
    
    return has_factual, boost


def enrich_temporal_context(text: str, session_date: str = None) -> str:
    """Enrich text with actual dates for temporal references
    
    Args:
        text: Original text
        session_date: Session date string (e.g., "1:56 pm on 8 May, 2023")
    
    Returns:
        Enriched text with actual dates
    """
    if not session_date:
        return text
    
    try:
        from dateutil import parser
        from datetime import timedelta
        session_dt = parser.parse(session_date)
    except Exception:
        return text
    
    text_lower = text.lower()
    enriched = text
    
    # Replace "yesterday" with actual date
    if 'yesterday' in text_lower:
        yesterday = session_dt - timedelta(days=1)
        date_str = yesterday.strftime("%d %B %Y")
        enriched = re.sub(
            r'\byesterday\b',
            f'yesterday ({date_str})',
            enriched,
            flags=re.IGNORECASE
        )
    
    # Replace "today" with actual date
    if 'today' in text_lower:
        date_str = session_dt.strftime("%d %B %Y")
        enriched = re.sub(
            r'\btoday\b',
            f'today ({date_str})',
            enriched,
            flags=re.IGNORECASE
        )
    
    # Replace "last week" with date range
    if 'last week' in text_lower:
        last_week_start = session_dt - timedelta(days=session_dt.weekday() + 7)
        last_week_end = last_week_start + timedelta(days=6)
        date_range = f"{last_week_start.strftime('%d %B')} - {last_week_end.strftime('%d %B %Y')}"
        enriched = re.sub(
            r'\blast week\b',
            f'last week ({date_range})',
            enriched,
            flags=re.IGNORECASE
        )
    
    return enriched

