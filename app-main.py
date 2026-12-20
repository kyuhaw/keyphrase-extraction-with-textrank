"""
Evaluation Application for Indonesian Keyphrase Extraction.

This module provides a web interface for evaluating the TextRank
keyphrase extraction algorithm against a test dataset with
known keywords from academic journals.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from flask import Flask, render_template
from flask_cors import CORS

from textrank import TextRank
from preprocessing import Preprocessing
from data import data


# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize TextRank instance
text_rank = TextRank()


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    tp: int = 0  # True Positives
    fp: int = 0  # False Positives
    fn: int = 0  # False Negatives
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0


def extract_keyphrases(text: str, top_n: int = 10) -> List[str]:
    """
    Extract keyphrases from Indonesian text.
    
    Args:
        text: Input text (title + abstract)
        top_n: Number of keyphrases to extract
        
    Returns:
        List of extracted keyphrases
    """
    preprocessor = Preprocessing(text)
    tokens = preprocessor.tokenize()
    filtered_tokens = preprocessor.remove_stopwords(tokens)
    candidate_words = preprocessor.pos_tag(filtered_tokens)
    
    return text_rank.extract(tokens, candidate_words, top_n)


def calculate_precision(tp: int, fp: int) -> float:
    """Calculate precision: TP / (TP + FP)"""
    total = tp + fp
    return round(tp / total, 3) if total > 0 else 0.0


def calculate_recall(tp: int, fn: int) -> float:
    """Calculate recall: TP / (TP + FN)"""
    total = tp + fn
    return round(tp / total, 3) if total > 0 else 0.0


def calculate_f1_score(precision: float, recall: float) -> float:
    """Calculate F1-score: 2 * (precision * recall) / (precision + recall)"""
    total = precision + recall
    return round(2 * precision * recall / total, 3) if total > 0 else 0.0


def evaluate_document(
    predicted_keywords: List[str],
    actual_keywords: List[str]
) -> EvaluationMetrics:
    """
    Evaluate predictions against ground truth.
    
    Args:
        predicted_keywords: Keywords extracted by the algorithm
        actual_keywords: Ground truth keywords from journal
        
    Returns:
        EvaluationMetrics with TP, FP, FN, precision, recall, F1
    """
    # Normalize keywords for comparison (lowercase)
    predicted_set = set(k.lower() for k in predicted_keywords)
    actual_set = set(k.lower() for k in actual_keywords)
    
    # Count matches
    tp = len(predicted_set & actual_set)
    fp = len(predicted_set - actual_set)
    fn = len(actual_set - predicted_set)
    
    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)
    f1 = calculate_f1_score(precision, recall)
    
    return EvaluationMetrics(
        tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1_score=f1
    )


def calculate_aggregate_metrics(
    precisions: List[float],
    recalls: List[float],
    f1_scores: List[float]
) -> Dict[str, float]:
    """
    Calculate aggregate (average) metrics.
    
    Args:
        precisions: List of precision values
        recalls: List of recall values
        f1_scores: List of F1-score values
        
    Returns:
        Dictionary with average precision, recall, and F1-score as percentages
    """
    n = len(precisions)
    return {
        "prec": round(sum(precisions) / n * 100, 2) if n > 0 else 0.0,
        "recall": round(sum(recalls) / n * 100, 2) if n > 0 else 0.0,
        "fscore": round(sum(f1_scores) / n * 100, 2) if n > 0 else 0.0
    }


@app.route('/')
def index():
    """
    Main evaluation page.
    
    Processes all documents in the test dataset, extracts keyphrases,
    and calculates evaluation metrics comparing against known keywords.
    """
    results = []
    all_metrics: List[EvaluationMetrics] = []
    
    for doc in data:
        # Combine title and abstract for better extraction
        text = f"{doc['title']} {doc['abstract']}"
        
        # Extract keyphrases
        predicted_keywords = extract_keyphrases(text)
        actual_keywords = doc["keyword_jurnal"]
        
        # Evaluate
        metrics = evaluate_document(predicted_keywords, actual_keywords)
        all_metrics.append(metrics)
        
        # Store result
        results.append({
            "title": doc["title"],
            "keyword_jurnal": actual_keywords,
            "keyword_program": predicted_keywords,
            "total": metrics.tp
        })
    
    # Prepare evaluation data for template
    eval_data = {
        "TP": [m.tp for m in all_metrics],
        "FP": [m.fp for m in all_metrics],
        "FN": [m.fn for m in all_metrics]
    }
    
    precisions = [m.precision for m in all_metrics]
    recalls = [m.recall for m in all_metrics]
    f1_scores = [m.f1_score for m in all_metrics]
    
    aggregate = calculate_aggregate_metrics(precisions, recalls, f1_scores)
    
    # Convert results to dict format expected by template
    result_dict = {i: r for i, r in enumerate(results)}
    
    return render_template(
        'index.html',
        data=result_dict,
        len=len(data),
        eval=eval_data,
        prec=precisions,
        recall=recalls,
        fscore=f1_scores,
        totale=aggregate
    )


if __name__ == "__main__":
    app.run(debug=True, port=5006)
