import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import CRFTagger

nltk.download("punkt")


class preprocessing:
    def __init__(self, sentences):
        self.sentences = sentences

    def token(self):
        lowerSentences = self.sentences.lower() # case folding
        token = word_tokenize(lowerSentences) # tokenizing
        return token

    def stopwords_filtering(self, token):
        stopwords = open("./stopwords/stopword.txt").read()
        stopwords_filtering = [word for word in token if not word in stopwords] # filtering stopwords
        return stopwords_filtering

    def tagger(self, stopwords_filtering):
        ctag = CRFTagger() # POS tagging
        ctag.set_model_file("./POS_Tagger/all_indo_man_tag_corpus_model.crf.tagger")
        tag = ctag.tag_sents([stopwords_filtering])
        candidate_tag = ['NN', 'JJ', 'FW']
        tag_filtering = [e for e in tag[0] if e[1] in candidate_tag] # filtering candidate POS tag
        tagger = [] # list of candidate word
        for i in tag_filtering:
            if i[0] not in tagger: # filtering duplicate word
                tagger.append(i[0])

        return tagger
