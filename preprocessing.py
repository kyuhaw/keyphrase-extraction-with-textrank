"""
Preprocessing module for Indonesian text processing.
Handles tokenization, stopword removal, and POS tagging.
"""

import os
from typing import List, Set
from pathlib import Path

import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import CRFTagger

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download("punkt", quiet=True)

# Get base directory for relative paths
BASE_DIR = Path(__file__).resolve().parent


class Preprocessing:
    """
    Text preprocessing pipeline for Indonesian keyphrase extraction.
    
    This class handles:
    - Text tokenization
    - Stopword removal
    - POS tagging using CRF model
    
    Attributes:
        sentences (str): Input text to be processed
        _stopwords_cache (Set[str]): Cached stopwords for performance
    """
    
    # Candidate POS tags for keyphrase extraction
    CANDIDATE_TAGS: List[str] = ['NN', 'JJ', 'FW']  # Noun, Adjective, Foreign Word
    
    # Class-level cache for stopwords
    _stopwords_cache: Set[str] = None
    _tagger_model: CRFTagger = None
    
    def __init__(self, sentences: str) -> None:
        """
        Initialize the preprocessing pipeline.
        
        Args:
            sentences: Input text to be processed
        """
        if not isinstance(sentences, str):
            raise TypeError("Input must be a string")
        self.sentences = sentences
        self._load_resources()
    
    @classmethod
    def _load_resources(cls) -> None:
        """Load stopwords and tagger model (cached at class level)."""
        if cls._stopwords_cache is None:
            stopwords_path = BASE_DIR / "stopwords" / "stopword.txt"
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                cls._stopwords_cache = set(f.read().split())
        
        if cls._tagger_model is None:
            cls._tagger_model = CRFTagger()
            model_path = BASE_DIR / "POS_Tagger" / "all_indo_man_tag_corpus_model.crf.tagger"
            cls._tagger_model.set_model_file(str(model_path))

    def tokenize(self) -> List[str]:
        """
        Tokenize the input text into words.
        
        Returns:
            List of lowercase tokens
        """
        lower_sentences = self.sentences.lower()
        tokens = word_tokenize(lower_sentences)
        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens to filter
            
        Returns:
            List of tokens without stopwords
        """
        return [word for word in tokens if word not in self._stopwords_cache]

    def pos_tag(self, tokens: List[str]) -> List[str]:
        """
        Perform POS tagging and filter candidate words.
        
        Extracts words with tags: NN (Noun), JJ (Adjective), FW (Foreign Word)
        
        Args:
            tokens: List of tokens to tag
            
        Returns:
            List of candidate words for keyphrase extraction
        """
        tagged_sentences = self._tagger_model.tag_sents([tokens])
        
        # Filter words with candidate POS tags
        candidate_words = [
            word for word, tag in tagged_sentences[0] 
            if tag in self.CANDIDATE_TAGS
        ]
        
        return candidate_words
    
    def process(self) -> tuple:
        """
        Run the complete preprocessing pipeline.
        
        Returns:
            Tuple of (all_tokens, candidate_words)
        """
        tokens = self.tokenize()
        filtered_tokens = self.remove_stopwords(tokens)
        candidate_words = self.pos_tag(filtered_tokens)
        return tokens, candidate_words


# Backward compatibility alias
preprocessing = Preprocessing
