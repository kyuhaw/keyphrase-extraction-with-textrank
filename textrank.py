"""
TextRank Algorithm implementation for keyphrase extraction.

This module implements the TextRank algorithm for extracting keyphrases
from Indonesian text, based on the PageRank algorithm.
"""

from typing import List, Dict, Tuple, Union, Optional
from collections import OrderedDict

import numpy as np


class TextRank:
    """
    TextRank algorithm for keyphrase extraction.
    
    TextRank is a graph-based ranking algorithm that identifies
    important words/phrases in a document based on the relationships
    between words in the text.
    
    Attributes:
        damping_factor (float): Damping factor for PageRank (default: 0.85)
        window_size (int): Co-occurrence window size (default: 4)
        max_iterations (int): Maximum iterations for convergence (default: 100)
        convergence_threshold (float): Convergence threshold (default: 1e-5)
    """
    
    def __init__(
        self,
        damping_factor: float = 0.85,
        window_size: int = 4,
        max_iterations: int = 100,
        convergence_threshold: float = 1e-5
    ) -> None:
        """
        Initialize TextRank with configurable parameters.
        
        Args:
            damping_factor: PageRank damping factor (0-1)
            window_size: Window size for word co-occurrence
            max_iterations: Maximum number of PageRank iterations
            convergence_threshold: Threshold for PageRank convergence
        """
        self.damping_factor = damping_factor
        self.window_size = window_size
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold

    def build_vocabulary(self, words: List[str]) -> Dict[str, int]:
        """
        Build vocabulary mapping from unique words.
        
        Args:
            words: List of candidate words
            
        Returns:
            OrderedDict mapping words to indices
        """
        vocab = OrderedDict()
        for idx, word in enumerate(words):
            if word not in vocab:
                vocab[word] = len(vocab)
        return vocab

    def get_co_occurrence_pairs(self, words: List[str]) -> List[Tuple[str, str]]:
        """
        Extract word pairs within co-occurrence window.
        
        Creates edges between words that appear within the window size
        of each other in the text.
        
        Args:
            words: List of candidate words
            
        Returns:
            List of unique word pairs (edges in the graph)
        """
        pairs = []
        seen_pairs = set()
        
        for i, word in enumerate(words):
            for j in range(i + 1, min(i + self.window_size, len(words))):
                pair = (word, words[j])
                if pair not in seen_pairs:
                    pairs.append(pair)
                    seen_pairs.add(pair)
        
        return pairs

    def build_adjacency_matrix(
        self, 
        word_pairs: List[Tuple[str, str]], 
        vocab: Dict[str, int]
    ) -> np.ndarray:
        """
        Build symmetric adjacency matrix from word pairs.
        
        Args:
            word_pairs: List of (word1, word2) tuples
            vocab: Vocabulary mapping words to indices
            
        Returns:
            Symmetric adjacency matrix (numpy array)
        """
        vocab_size = len(vocab)
        matrix = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        
        for word1, word2 in word_pairs:
            i, j = vocab[word1], vocab[word2]
            matrix[i][j] = 1.0
        
        # Make matrix symmetric (undirected graph)
        matrix = matrix + matrix.T - np.diag(matrix.diagonal())
        
        return matrix

    def compute_pagerank(
        self, 
        vocab: Dict[str, int], 
        adjacency_matrix: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute PageRank scores for each word.
        
        Args:
            vocab: Vocabulary mapping words to indices
            adjacency_matrix: Graph adjacency matrix
            
        Returns:
            Dictionary mapping words to their PageRank scores
        """
        # Normalize adjacency matrix
        col_sum = np.sum(adjacency_matrix, axis=0)
        normalized_matrix = np.divide(
            adjacency_matrix, 
            col_sum, 
            where=col_sum != 0
        )
        
        # Initialize PageRank scores
        n = len(vocab)
        pr_scores = np.ones(n)
        
        # Iterate until convergence
        for _ in range(self.max_iterations):
            prev_sum = np.sum(pr_scores)
            pr_scores = (1 - self.damping_factor) + self.damping_factor * np.dot(normalized_matrix, pr_scores)
            
            if abs(prev_sum - np.sum(pr_scores)) < self.convergence_threshold:
                break
        
        # Map scores back to words
        word_scores = {word: pr_scores[idx] for word, idx in vocab.items()}
        
        return word_scores

    def extract_keyphrases(
        self,
        all_tokens: List[str],
        word_scores: Dict[str, float],
        top_n: Union[int, str] = 10,
        max_phrase_length: int = 3
    ) -> List[str]:
        """
        Extract top keyphrases based on word scores.
        
        Combines adjacent significant words to form multi-word keyphrases.
        
        Args:
            all_tokens: All tokens from the original text
            word_scores: PageRank scores for candidate words
            top_n: Number of keyphrases to return, or "all" for all
            max_phrase_length: Maximum words in a phrase (default: 3)
            
        Returns:
            List of top keyphrases sorted by score
        """
        candidates = []
        n = len(all_tokens)
        
        for i in range(n):
            token = all_tokens[i]
            if token not in word_scores:
                continue
            
            # Single word
            candidates.append((token, word_scores[token]))
            
            # Try multi-word phrases
            for phrase_len in range(2, min(max_phrase_length + 1, n - i + 1)):
                phrase_tokens = all_tokens[i:i + phrase_len]
                
                # Check if all tokens in phrase are in vocabulary
                if all(t in word_scores for t in phrase_tokens):
                    phrase = ' '.join(phrase_tokens)
                    phrase_score = sum(word_scores[t] for t in phrase_tokens)
                    candidates.append((phrase, phrase_score))
        
        # Remove duplicates while preserving order
        seen = set()
        unique_candidates = []
        for phrase, score in candidates:
            if phrase not in seen:
                seen.add(phrase)
                unique_candidates.append((phrase, score))
        
        # Sort by score descending
        unique_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Extract phrases
        if top_n == "all":
            return [phrase for phrase, _ in unique_candidates]
        
        return [phrase for phrase, _ in unique_candidates[:int(top_n)]]

    def extract(
        self, 
        tokens: List[str], 
        candidate_words: List[str], 
        top_n: Union[int, str] = 10
    ) -> List[str]:
        """
        Complete keyphrase extraction pipeline.
        
        Args:
            tokens: All tokens from the original text
            candidate_words: Filtered candidate words (nouns, adjectives, etc.)
            top_n: Number of keyphrases to return
            
        Returns:
            List of extracted keyphrases
        """
        if not candidate_words:
            return []
        
        vocab = self.build_vocabulary(candidate_words)
        word_pairs = self.get_co_occurrence_pairs(candidate_words)
        
        if not word_pairs:
            return list(vocab.keys())[:top_n if isinstance(top_n, int) else len(vocab)]
        
        adj_matrix = self.build_adjacency_matrix(word_pairs, vocab)
        word_scores = self.compute_pagerank(vocab, adj_matrix)
        keyphrases = self.extract_keyphrases(tokens, word_scores, top_n)
        
        return keyphrases


# Backward compatibility - old class interface
class textrank:
    """Legacy interface for backward compatibility."""
    
    def __init__(self):
        self._ranker = TextRank()
    
    def get_vocab(self, tagger):
        return self._ranker.build_vocabulary(tagger)
    
    def get_token_pairs(self, tagger):
        return self._ranker.get_co_occurrence_pairs(tagger)
    
    def get_matrix(self, token_pairs, vocab):
        return self._ranker.build_adjacency_matrix(token_pairs, vocab)
    
    def get_node_weight(self, vocab, g):
        return self._ranker.compute_pagerank(vocab, g)
    
    def get_ranking(self, token, matrix_scor, total_key=10):
        return self._ranker.extract_keyphrases(token, matrix_scor, total_key)
