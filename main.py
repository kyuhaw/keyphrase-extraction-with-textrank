from textrank import textrank
from preprocessing import preprocessing

def main_keyphrase_extraction(self, data, total_keyphrase_extraction):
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

    return {"keyphrases": selected_keyphrase}

def get_score_keyphrase(self, data, total_keyphrase_extraction, limit):
    abstract = data["abstract"]
    # keyphrase = data["keyphrase"]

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
    ranking_limit = tr.ranking_limit(phrase, ranking, int(limit))
    selected_keyphrase = tr.selected_keyphrase_with_score(ranking, total_keyphrase_extraction)


    return {
        "ranking_every_syllable": ranking_limit,
        "selected_keyphrase_with_score": selected_keyphrase
    }