"""
REST API for Indonesian Keyphrase Extraction using TextRank.

This module provides a Flask-based REST API for extracting keyphrases
from Indonesian text using the TextRank algorithm.
"""

from flask import Flask, request, jsonify
from flask_restful import Resource, Api
from flask_cors import CORS

from textrank import TextRank
from preprocessing import Preprocessing


# Initialize Flask app
app = Flask(__name__)
api = Api(app)
CORS(app)

# Initialize TextRank instance (reusable)
text_rank = TextRank()


class KeyphraseExtractor(Resource):
    """
    REST API endpoint for keyphrase extraction.
    
    Endpoints:
        GET /modeltextrank - Returns API info
        POST /modeltextrank - Extract keyphrases from abstract
        POST /modeltextrank/<keyphrase> - Extract specific number of keyphrases
    """
    
    def get(self):
        """Return API information and usage."""
        return {
            "name": "Indonesian Keyphrase Extraction API",
            "version": "2.0.0",
            "description": "Extract keyphrases from Indonesian text using TextRank algorithm",
            "usage": {
                "method": "POST",
                "body": {"abstract": "Your Indonesian text here"},
                "parameter": "Optional: number of keyphrases (default: 10)"
            }
        }

    def post(self, keyphrase: str = "10"):
        """
        Extract keyphrases from the provided text.
        
        Args:
            keyphrase: Number of keyphrases to extract (default: 10)
                       Use "all" to return all keyphrases
        
        Request Body:
            {
                "abstract": "Indonesian text to extract keyphrases from"
            }
        
        Returns:
            {
                "keyphrases": ["phrase1", "phrase2", ...],
                "count": number_of_keyphrases
            }
        """
        # Validate request
        data = request.get_json()
        
        if not data or "abstract" not in data:
            return {
                "error": "Missing 'abstract' field in request body",
                "status": 400
            }, 400
        
        abstract = data["abstract"]
        
        if not abstract or not abstract.strip():
            return {
                "error": "Abstract cannot be empty",
                "status": 400
            }, 400
        
        try:
            # Preprocess text
            preprocessor = Preprocessing(abstract)
            tokens = preprocessor.tokenize()
            filtered_tokens = preprocessor.remove_stopwords(tokens)
            candidate_words = preprocessor.pos_tag(filtered_tokens)
            
            # Extract keyphrases
            keyphrases = text_rank.extract(tokens, candidate_words, keyphrase)
            
            return {
                "keyphrases": keyphrases,
                "count": len(keyphrases)
            }
            
        except Exception as e:
            return {
                "error": f"Processing error: {str(e)}",
                "status": 500
            }, 500


# Health check endpoint
class HealthCheck(Resource):
    """Health check endpoint for monitoring."""
    
    def get(self):
        return {"status": "healthy", "service": "keyphrase-extraction-api"}


# Register API endpoints
api.add_resource(KeyphraseExtractor, "/modeltextrank", "/modeltextrank/<keyphrase>")
api.add_resource(HealthCheck, "/health")


if __name__ == "__main__":
    app.run(debug=True, port=5005)
