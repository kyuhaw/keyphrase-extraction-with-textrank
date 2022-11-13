from flask import Flask, render_template
from flask_cors import CORS
from textrank import textrank
from preprocessing import preprocessing
from data import data

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    result = {}
    key = []
    total_key = []
    eval = {
      "TP": [],
      "FP": [],
      "FN": []
    }

    for i, x in enumerate(data):
      key.append(keyphrase(x["abstract"] + " "+ x["title"]))
    
    k = 0
    for i in range(0, len(data)):
      for j in key[i]:
        if j in data[i]["keyword_jurnal"]:
          k += 1
      total_key.append(k)
      k = 0

    for i, x in enumerate(data):
      result[i] = {
        "title": x['title'], 
        "keyword_jurnal": x['keyword_jurnal'], 
        "keyword_program": keyphrase(x['abstract']),
        "total": total_key[i]
        }
      eval["TP"] = total_key
      eval["FP"].append(len(result[i]["keyword_program"]) - total_key[i])
      eval["FN"].append(len(result[i]["keyword_jurnal"]) - total_key[i])

    prec = []
    recall = []
    fscore = []

    for i, x in enumerate(total_key):
      prec.append(precision(eval["TP"][i], eval["FP"][i]))

    for i, x in enumerate(total_key):
      recall.append(recalle(eval["TP"][i], eval["FN"][i]))

    for i, x in enumerate(total_key):
      fscore.append(fscor(recall[i], prec[i]))


    return render_template('index.html', data=result, len = len(data), eval=eval, prec=prec, recall=recall, fscore=fscore, totale=totale(prec, recall, fscore))

def precision(TP, FP):
  return round((TP / (TP + FP)), 3)

def recalle(TP, FN):
  return round((TP / (TP + FN)), 3)

def fscor(recall, precision):
  result = recall + precision
  if result == 0:
    return 0
  else:
    return round(((2*recall*precision) / result), 3)

def totale(prec, recall, fscore):
  total = {}
  res = 0

  for x in prec:
    res += x
  total["prec"] = round((res / len(prec) * 100), 3)

  res = 0
  for x in recall:
    res += x
  total["recall"] = round((res / len(recall) * 100), 3)
  res = 0
  for x in fscore:
    res += x
  total["fscore"] = round((res / len(fscore) * 100), 3)

  return total

def keyphrase(abstract):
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
    selected_keyphrase = tr.selected_keyphrase(ranking, 5)

    return selected_keyphrase


if __name__ == "__main__":
    app.run(debug=True, port=5005)
