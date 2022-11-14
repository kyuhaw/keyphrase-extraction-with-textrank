from flask import Flask, request
from flask_restful import Resource, Api
from flask_cors import CORS
from main import main_keyphrase_extraction

app = Flask(__name__)
api = Api(app)
CORS(app)

class keyphrase(Resource):

    def post(self, total_keyphrase_extraction="all"):
        data = request.json
        response = main_keyphrase_extraction(self, data, total_keyphrase_extraction)
        return response
    

api.add_resource(keyphrase, "/keyphrase_extraction", "/keyphrase_extraction/<total_keyphrase_extraction>")

if __name__ == "__main__":
    app.run(debug=True, port=5005)
