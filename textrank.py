import numpy as np
from collections import OrderedDict

# import sys # for debugging
# np.set_printoptions(threshold=sys.maxsize) # print all array

class textrank:
    def vocabulary_numbering(self, tagger):
        vocabulary = OrderedDict()
        i = 0

        for word in tagger:
            if word not in vocabulary:
                vocabulary[word] = i  # numbering
                i += 1

        return vocabulary

    def token_pairs(self, tagger):
        token_pairs = list()

        for i, word in enumerate(tagger):
            for j in range(i+1, i+4):  # 4 is the window size
                if j >= len(tagger):
                    break
                pair = (word, tagger[j])
                if pair not in token_pairs:
                    token_pairs.append(pair)

        return token_pairs

    def matrix(self, token_pairs, vocab):
        vocab_size = len(vocab)
        matrix = np.zeros((vocab_size, vocab_size), dtype='float')  # create a matrix of size vocab_size * vocab_size

        for word1, word2 in token_pairs:
            i, j = vocab[word1], vocab[word2]
            matrix[i][j] = 1  # if word1 and word2 are connected, then the value of the matrix at the position of word1 and word2 is 1

        matrix = matrix + matrix.T - np.diag(matrix.diagonal())  # undirected graph
        return matrix

    def word_weighting(self, vocab, matrix):
        normalize = np.sum(matrix, axis=0)
        matrix_normalize = np.divide(matrix, normalize, where=normalize != 0)
        initial_value = np.array([1] * len(vocab))  # initial value of pagerank
        previous_value = 0
        for epoch in range(10):
            initial_value = (1-0.85) + 0.85 * np.dot(matrix_normalize, initial_value)
            # if the difference between the previous value and the current value is less than 1e-5, then stop the iteration
            if abs(previous_value - sum(initial_value)) < 1e-5:
                break
            else:
                previous_value = sum(initial_value)
        # word_weight is a dictionary, the key is the word, and the value is the pagerank value of the word
        word_weight = dict(zip(vocab, initial_value))
        return word_weight

    def extract_phrase(self, token, word_weight):
        phrase = {
          "unigram": [],
          "bigram": [],
          "trigam": []
        }
        
        for word in range(len(token)):
            if token[word] in word_weight:
                phrase["unigram"].append((token[word], word_weight[token[word]])) # add the word and its pagerank value to the unigram list
                try:
                    if token[word+1] in word_weight:
                        phrase['bigram'].append((token[word]+" "+token[word+1],
                                      word_weight[token[word]]+word_weight[token[word+1]])) # add the word and its pagerank value to the bigram list
                        try:
                            if token[word+2] in word_weight:
                                phrase['trigam'].append((token[word]+" "+token[word+1]+" "+token[word+2],
                                              word_weight[token[word]]+word_weight[token[word+1]]+word_weight[token[word+2]])) # add the word and its pagerank value to the trigam list
                        except:
                            pass
                except:
                    pass
                  
        for key in phrase:
          phrase[key] = list(set(phrase[key])) # remove duplicate word
        
        return phrase
    
    def ranking(self, phrase):
        ranking = {
          "unigram": [],
          "bigram": [],
          "trigam": []
        }
        for key in phrase:
            ranking[key] = sorted(phrase[key], key=lambda x: x[1], reverse=True) # sort the word according to the pagerank value

        return ranking
      
    def selected_keyphrase(self, ranking, total_keyphrase_extraction):
        selected_keyphrase = []
        
        def result(selected_keyphrase):
            selected = sorted(selected_keyphrase, key=lambda x: x[1], reverse=True) # sort the word according to the pagerank value
            selected = [keyphrase[0] for keyphrase in selected] # get the word from the selected_keyphrase list
            return selected
          
        if total_keyphrase_extraction == "all": # if the total_keyphrase_extraction is all, then return all the keyphrase
            for key in ranking:
              for keyphrase in ranking[key]:
                selected_keyphrase.append(keyphrase)
            return result(selected_keyphrase)
        
        total_key = int(total_keyphrase_extraction)
        
        while len(selected_keyphrase) < total_key: # if the number of keyphrase is less than the total keyphrase extraction, then continue to extract keyphrase 
          limit = 0
          for key in ranking:
              limit += len(ranking[key])
              if len(ranking[key]) > 0: # if the list is not empty, then extract the keyphrase
                  selected_keyphrase.append(ranking[key].pop(0)) # select the top 10 words from the unigram, bigram, and trigam lists
                  if len(selected_keyphrase) == total_key:
                      break
          if limit == 0: # if the list is empty, then stop the extraction
              return result(selected_keyphrase)
                  
        return result(selected_keyphrase) 
