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
        stopwords_filtering = [word for word in token if not word in stopwords] # stopwords filtering
        return stopwords_filtering

    def tagger(self, stopwords_filtering):
        ctag = CRFTagger() # POS tagging
        ctag.set_model_file("./POS_Tagger/all_indo_man_tag_corpus_model.crf.tagger")
        tag = ctag.tag_sents([stopwords_filtering])
        candidate_tag = ['NN', 'JJ', 'FW', 'NNP', 'NNG']
        tag_filtering = [e for e in tag[0] if e[1] in candidate_tag] # filtering candidate POS tag
        tagger = [] # list of candidate word
        for i in tag_filtering:
            tagger.append(i[0])
        return tagger

    def extract_phrase(self, token, tagger):
        phrase = []

        for word in range(len(token)):
            # add the word and its pagerank value to the unigram list
            if token[word] in tagger:
                phrase.append((token[word]))
                try:
                    if token[word+1] in tagger:
                        phrase.append((token[word]+" "+token[word+1]))  # add the word and its pagerank value to the bigram list
                        try:
                            if token[word+2] in tagger:
                                phrase.append((token[word]+" "+token[word+1]+" "+token[word+2]))  # add the word and its pagerank value to the trigam list
                        except:
                            pass
                except:
                    pass
        return phrase