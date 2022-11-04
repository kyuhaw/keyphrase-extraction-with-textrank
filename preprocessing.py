import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import CRFTagger

nltk.download("punkt")

class preprocessing:
    def __init__(self, sentences):
        self.sentences = sentences

    def token(self):
        lowerSentences = self.sentences.lower()
        token = word_tokenize(lowerSentences) # huruf besar/kecil tidak berpengaruh terhadap hasil keyphrase
        # token = word_tokenize(self.sentences)
        return token

    def stopwords(self, token):
        stopwords = open("./stopwords/stopword.txt").read()
        filter_stopwords = [word for word in token if not word in stopwords]
        return filter_stopwords

    def tagger(self, stopwords):
        ctag = CRFTagger()
        ctag.set_model_file("./POS_Tagger/all_indo_man_tag_corpus_model.crf.tagger")
        tag = ctag.tag_sents([stopwords])
        candidate_tag = ['NN', 'JJ', 'FW', 'NNP']
        # candidate_tag = ['NN', 'JJ', 'FW', 'VB', 'NNP']
        result_tag = [e for e in tag[0] if e[1] in candidate_tag]
        tagger = []
        for i in result_tag:
            # if i[0] not in tagger: # filtered duplicate words
                tagger.append(i[0])
        return tagger
