from textrank import textrank
from preprocessing import preprocessing

def main_keyphrase_extraction(self, data, total_keyphrase_extraction):
    abstract = data["abstract"]
    title = data["title"]
    data_join = abstract + " " + title

    pre = preprocessing(data_join)
    token = pre.token()
    stopwords = pre.stopwords_filtering(token)
    tagger = pre.tagger(stopwords)
    extract_phrase = pre.extract_phrase(token, tagger)

    tr = textrank()
    vocab = tr.vocabulary_numbering(extract_phrase)
    token_pairs = tr.token_pairs(extract_phrase)
    matrix = tr.matrix(token_pairs, vocab)
    word_weight = tr.word_weighting(vocab, matrix)
    ranking = tr.ranking(word_weight)
    selected_keyphrase = tr.selected_keyphrase(ranking, total_keyphrase_extraction)

    return {"keyphrases": selected_keyphrase}