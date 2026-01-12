"""Text analysis utilities for domain-agnostic keyword extraction and similarity"""
import re
from typing import Set, List, Tuple
from collections import Counter
import math


def extract_important_words(text: str, min_length: int = 2) -> Set[str]:
    """
    Extract important words from text using statistical methods (not hardcoded lists).
    
    Uses TF-IDF-like approach: words that appear frequently in the text but are
    not common stop words are considered important.
    
    Args:
        text: Input text
        min_length: Minimum word length (but important short words are kept)
    
    Returns:
        Set of important words
    """
    # Extract all words
    words = re.findall(r'\b\w+\b', text.lower())
    
    # Common stop words (language-agnostic, no domain-specific terms)
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this', 'that',
        'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
        'where', 'when', 'why', 'how', 'if', 'then', 'else', 'so', 'than', 'as', 'from', 'up',
        'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'out', 'off',
        'over', 'under', 'again', 'further', 'once', 'here', 'there', 'all', 'each', 'both',
        'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
        'same', 'too', 'very', 'just', 'now', 'need', 'get', 'use', 'work', 'make', 'take',
        'come', 'see', 'know', 'think', 'look', 'want', 'give', 'tell', 'find', 'ask', 'try',
        'help', 'keep', 'let', 'put', 'say', 'go', 'way', 'well', 'also', 'back', 'first',
        'new', 'one', 'two', 'many', 'much', 'time', 'year', 'day', 'week', 'month'
    }
    
    # Count word frequencies
    word_counts = Counter(words)
    total_words = len(words)
    
    # Calculate importance score for each word
    # Importance = frequency * (1 - common_word_penalty)
    important_words = set()
    
    for word, count in word_counts.items():
        # Skip stop words
        if word in stop_words:
            continue
        
        # Calculate term frequency (TF)
        tf = count / total_words if total_words > 0 else 0
        
        # Words that appear multiple times are more important
        # Short words (2-3 chars) need higher frequency to be important
        # Long words are inherently more specific/important
        if len(word) >= min_length:
            # Base importance: TF weighted by word length
            # Longer words are more specific, shorter words need higher frequency
            length_bonus = 1.0 + (len(word) - min_length) * 0.1
            importance = tf * length_bonus
            
            # Keep words that are important enough
            # For short words (2-3 chars), require higher frequency
            if len(word) <= 3:
                if count >= 2 or importance > 0.05:  # Must appear at least twice or be very frequent
                    important_words.add(word)
            else:
                if count >= 1:  # Longer words are important even if they appear once
                    important_words.add(word)
    
    return important_words


def extract_phrases(text: str, n: int = 2) -> Set[str]:
    """
    Extract n-gram phrases from text.
    
    Args:
        text: Input text
        n: N-gram size (default: 2 for bigrams)
    
    Returns:
        Set of phrases
    """
    words = re.findall(r'\b\w+\b', text.lower())
    phrases = set()
    
    for i in range(len(words) - n + 1):
        phrase = ' '.join(words[i:i+n])
        phrases.add(phrase)
    
    return phrases


def calculate_word_similarity(text1: str, text2: str) -> Tuple[float, float, float, int]:
    """
    Calculate word-level similarity between two texts using statistical methods.
    
    Returns:
        Tuple of (jaccard_similarity, context_coverage, memory_coverage, overlap_count)
    """
    words1 = extract_important_words(text1)
    words2 = extract_important_words(text2)
    
    # Calculate overlap
    overlap = words1 & words2
    union = words1 | words2
    
    # Jaccard similarity
    jaccard = len(overlap) / len(union) if len(union) > 0 else 0.0
    
    # Coverage metrics
    context_coverage = len(overlap) / len(words1) if len(words1) > 0 else 0.0
    memory_coverage = len(overlap) / len(words2) if len(words2) > 0 else 0.0
    
    return jaccard, context_coverage, memory_coverage, len(overlap)


def calculate_phrase_similarity(text1: str, text2: str, n: int = 2) -> int:
    """
    Calculate phrase-level similarity (n-gram overlap).
    
    Args:
        text1: First text
        text2: Second text
        n: N-gram size
    
    Returns:
        Number of overlapping phrases
    """
    phrases1 = extract_phrases(text1, n)
    phrases2 = extract_phrases(text2, n)
    
    return len(phrases1 & phrases2)


def identify_key_terms(text: str, top_k: int = 10) -> List[Tuple[str, float]]:
    """
    Identify key terms in text using TF-based scoring (simplified TF-IDF).
    
    Args:
        text: Input text
        top_k: Number of top terms to return
    
    Returns:
        List of (term, score) tuples sorted by importance
    """
    words = re.findall(r'\b\w+\b', text.lower())
    word_counts = Counter(words)
    total_words = len(words)
    
    # Common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this', 'that',
        'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
        'where', 'when', 'why', 'how', 'if', 'then', 'else', 'so', 'than', 'as', 'from', 'up',
        'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'out', 'off',
        'over', 'under', 'again', 'further', 'once', 'here', 'there', 'all', 'each', 'both',
        'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
        'same', 'too', 'very', 'just', 'now'
    }
    
    # Calculate TF scores
    term_scores = []
    for word, count in word_counts.items():
        if word not in stop_words and len(word) >= 2:
            tf = count / total_words if total_words > 0 else 0
            # Weight by length (longer words are more specific)
            length_weight = 1.0 + (len(word) - 2) * 0.1
            score = tf * length_weight
            term_scores.append((word, score))
    
    # Sort by score and return top k
    term_scores.sort(key=lambda x: x[1], reverse=True)
    return term_scores[:top_k]




