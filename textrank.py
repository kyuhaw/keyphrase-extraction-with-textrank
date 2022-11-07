import nltk
import numpy as np
from collections import OrderedDict


class textrank:
    def get_vocab(self, tagger):
        vocab = OrderedDict()
        i = 0
        for sentence in tagger:
            if sentence not in vocab:
                vocab[sentence] = i
                i += 1
        return vocab

    def get_token_pairs(self, tagger):
        token_pairs = list()
        for i, word in enumerate(tagger):
            for j in range(i+1, i+4):
                if j >= len(tagger):
                    break
                pair = (word, tagger[j])
                if pair not in token_pairs:
                    token_pairs.append(pair)
        return token_pairs

    def get_matrix(self, token_pairs, vocab):
        vocab_size = len(vocab)
        g = np.zeros((vocab_size, vocab_size), dtype='float')
        for word1, word2 in token_pairs:
            i, j = vocab[word1], vocab[word2]
            g[i][j] = 1
        g = g + g.T - np.diag(g.diagonal())
        return g

    def get_node_weight(self, vocab, g):
        norm = np.sum(g, axis=0)
        g_norm = np.divide(g, norm, where=norm != 0)
        pr = np.array([1] * len(vocab))
        previous_pr = 0
        for epoch in range(10):
            pr = (1-0.85) + 0.85 * np.dot(g_norm, pr)
            if abs(previous_pr - sum(pr)) < 1e-5:
                break
            else:
                previous_pr = sum(pr)
        node_weight = dict()
        for word, index in vocab.items():
            node_weight[word] = pr[index]
        return node_weight

    def get_ranking(self, token, matrix_scor, total_key):
        kata = []
        for i, n in enumerate(token):
            kata.append(n)

        result = []
        k = 1
        l = 1
        for n in range(len(kata)):
            if kata[n] in matrix_scor:
                result.append([kata[n], matrix_scor[f'{kata[n]}']])
                if k < 11:
                    try:
                        if kata[n+1] in matrix_scor:  # problem if data sedikit
                            result.append([kata[n] + ' ' + kata[n+1],
                                          matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}']])
                            k += 1
                            if l < 1:
                                try:
                                    if kata[n+2] in matrix_scor:  # problem if data sedikit
                                        result.append([kata[n] + ' ' + kata[n+1] + ' ' + kata[n+2],
                                                      matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}'] + matrix_scor[f'{kata[n+2]}']])
                                        l += 1
                                except:
                                    pass
                    except:
                        pass

        after_filtered = []
        for i in result:
            if i not in after_filtered:
                after_filtered.append(i)
        for x in range(len(after_filtered)):
            for y in range(len(after_filtered) - x - 1):
                if after_filtered[y][1] < after_filtered[y+1][1]:
                    after_filtered[y], after_filtered[y+1] = after_filtered[y+1], after_filtered[y]

        rank = []

        for i, r in enumerate(after_filtered):
            if total_key == "all":
                rank.append(r[0])
            else:
                if i < int(total_key):
                    rank.append(r[0])
            # if i < total_key:
            #     rank.append(r[0])
            # if r[1] > 1.5:
            # rank.append(r[0])
            # rank.append({r[0], r[1]})

        return rank
