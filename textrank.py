import numpy as np
from collections import OrderedDict

import sys # for debugging
np.set_printoptions(threshold=sys.maxsize) # print all array

class textrank:
    def vocabulary_numbering(self, extract_phrase):
        vocabulary = OrderedDict()
        i = 0

        for word in extract_phrase:
            if word not in vocabulary:
                vocabulary[word] = i  # numbering
                i += 1

        return vocabulary

    def token_pairs(self, extract_phrase):
        token_pairs = list()

        for i, word in enumerate(extract_phrase):
            for j in range(i+1, i+4):  # 4 is the window size
                if j >= len(extract_phrase):
                    break
                pair = (word, extract_phrase[j])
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
            if abs(previous_value - sum(initial_value)) < 1e-5: # 1e-5 is the threshold
                break
            else:
                previous_value = sum(initial_value)
        # word_weight is a dictionary, the key is the word, and the value is the pagerank value of the word
        word_weight = dict(zip(vocab, initial_value))
        return word_weight

    def ranking(self, word_weight):
        ranking = sorted(word_weight.items(), key=lambda x: x[1], reverse=True) # sort the word_weight dictionary by the value of the pagerank
        phrase = []
        for i in ranking:
            phrase.append(i[0])
        return phrase

    def selected_keyphrase(self, ranking, total_keyphrase_extraction):
        selected_keyphrase = []
        
        if total_keyphrase_extraction == "all":
            for key in ranking:
                selected_keyphrase.append(key)
            return selected_keyphrase
        
        total_key = int(total_keyphrase_extraction)
        
        for key in ranking:
            if len(selected_keyphrase) < total_key:
                selected_keyphrase.append(key)

        return selected_keyphrase