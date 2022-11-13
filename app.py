from flask import Flask, request
from flask_restful import Resource, Api
from flask_cors import CORS
from textrank import textrank
from preprocessing import preprocessing

app = Flask(__name__)
api = Api(app)
CORS(app)

result = {}

class Model(Resource):
    # def get(self):
    #     return result

    def post(self, total_keyphrase_extraction="5"):
        data = request.json
        abstract = data["abstract"]

        pre = preprocessing(abstract)
        token = pre.token()
        stopwords = pre.stopwords_filtering(token)
        tagger = pre.tagger(stopwords)

        tr = textrank()
        vocab = tr.vocabulary_numbering(tagger)
        token_pairs = tr.token_pairs(tagger)
        matrix = tr.matrix(token_pairs, vocab)
        node_weight = tr.word_weighting(vocab, matrix)
        phrase = tr.extract_phrase(token, node_weight)
        ranking = tr.ranking(phrase)
        selected_keyphrase = tr.selected_keyphrase(ranking, total_keyphrase_extraction)

        response = {"keyphrases": selected_keyphrase}
        return response

api.add_resource(Model, "/modeltextrank", "/modeltextrank/<total_keyphrase_extraction>")

if __name__ == "__main__":
    app.run(debug=True, port=5005)
