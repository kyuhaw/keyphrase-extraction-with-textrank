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
    def get(self):
        return result

    def post(self, keyphrase="10"):
        data = request.json
        abstract = data["abstract"]
        # total_key = int(keyphrase)

        pre = preprocessing(abstract)
        token = pre.token()
        stopwords = pre.stopwords(token)
        tagger = pre.tagger(stopwords)

        tr = textrank()
        vocab = tr.get_vocab(tagger)
        token_pairs = tr.get_token_pairs(tagger)
        matrix = tr.get_matrix(token_pairs, vocab)
        node_weight = tr.get_node_weight(vocab, matrix)
        ranking = tr.get_ranking(token, node_weight, keyphrase)

        response = {"keyphrases": ranking}
        return response

api.add_resource(Model, "/modeltextrank", "/modeltextrank/<keyphrase>")

if __name__ == "__main__":
    app.run(debug=True, port=5005)
