import nltk
import numpy as np
from collections import OrderedDict

np.set_printoptions(threshold=np.inf)


class textrank:
    def get_vocab(self, tagger):
        vocab = {}
        i = 0
        for sentence in tagger:
            if sentence not in vocab:
                vocab[sentence] = i
                i += 1
        return vocab

    def get_token_pairs(self, tagger):
        token_pairs = []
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
        matrix = np.zeros((vocab_size, vocab_size))

        for word1, word2 in token_pairs:
            i, j = vocab[word1], vocab[word2]
            matrix[i][j] = 1
        # - np.diag (optional) => karna ilai diagonal pasti selalu 0
        matrix = matrix + matrix.T - np.diag(matrix.diagonal())
        return matrix

    def get_node_weight(self, vocab, matrix):
        norm = np.sum(matrix, axis=0)
        matrix_norm = np.divide(matrix, norm,  where=norm != 0)
        pr = np.array([1] * len(vocab))

        previous_pr = 0
        for epoch in range(10):
            pr = (1-0.85) + 0.85 * np.dot(matrix_norm, pr)
            if abs(previous_pr - sum(pr)) < 0.5:  # 1e-5 = 1 × 10−5. In other words, 0.00001.
                break
            else:
                previous_pr = sum(pr)
        node_weight = {}
        # tes = []
        for word, index in vocab.items():
            # tes.append(index)
            node_weight[word] = pr[index]
        return node_weight

    def get_ranking(self, token, matrix_scor):
        scor = []
        for w in matrix_scor:
            scor.append(w)

        kata = []
        for i, n in enumerate(token):
            kata.append(n)

        word = []
        # word2 = []
        # word3 = []

        k = 1
        l = 1
        for n in range(len(kata)):
            if kata[n] in matrix_scor:
                word.append([kata[n], matrix_scor[f'{kata[n]}']])
                if k < 10:
                    try:
                        if kata[n+1] in matrix_scor: # problem if data sedikit
                            word.append([kata[n] + ' ' + kata[n+1], matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}']])
                            k += 1
                            if l < 10:
                                try:
                                    if kata[n+2] in matrix_scor: # problem if data sedikit
                                        word.append([kata[n] + ' ' + kata[n+1] + ' ' + kata[n+2], matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}'] + matrix_scor[f'{kata[n+2]}']])
                                except:
                                    break
                                l += 1
                    except:
                        break

        # for n in range(len(kata)):
        #     if kata[n] in matrix_scor:
        #         word1.append([kata[n], matrix_scor[f'{kata[n]}']])
        #         if kata[n+1] in matrix_scor:  # problem if data sedikit
        #             word2.append([kata[n] + ' ' + kata[n+1], matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}']])
        #             if kata[n+2] in matrix_scor:  # problem if data sedikit
        #                 word3.append([kata[n] + ' ' + kata[n+1] + ' ' + kata[n+2],
        #                              matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}'] + matrix_scor[f'{kata[n+2]}']])

        # for n in range(len(kata)):
        #     if kata[n] in matrix_scor:
        #         word1.append([kata[n], matrix_scor[f'{kata[n]}']])
        #         # if k < 5:
        #         try:
        #             if kata[n+1] in matrix_scor: # problem if data sedikit
        #                 word2.append([kata[n] + ' ' + kata[n+1], matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}']])
        #                 try:
        #                     if kata[n+2] in matrix_scor: # problem if data sedikit
        #                         word3.append([kata[n] + ' ' + kata[n+1] + ' ' + kata[n+2], matrix_scor[f'{kata[n]}'] + matrix_scor[f'{kata[n+1]}'] + matrix_scor[f'{kata[n+2]}']])
        #                 except:
        #                     break
        #         except:
        #             break
                    # k += 1
                    # if l < 10:
                            # l += 1

        # after_filtered = []
        # rank = []

        # for i in word1:
        #     if i not in after_filtered:
        #         after_filtered.append(i)
        # for x in range(len(after_filtered)):
        #     for y in range(len(after_filtered) - x - 1):
        #         if after_filtered[y][1] < after_filtered[y+1][1]:
        #             after_filtered[y], after_filtered[y+1] = after_filtered[y+1], after_filtered[y]
        # for i, r in enumerate(after_filtered):
        #     # if r[0] not in rank:
        #         # if i < 5:
        #             rank.append(r[0])

        # after_filtered = []
        # for i in word2:
        #     if i not in after_filtered:
        #         after_filtered.append(i)
        # for x in range(len(after_filtered)):
        #     for y in range(len(after_filtered) - x - 1):
        #         if after_filtered[y][1] < after_filtered[y+1][1]:
        #             after_filtered[y], after_filtered[y+1] = after_filtered[y+1], after_filtered[y]
        # for i, r in enumerate(after_filtered):
        #     # if i < 3:
        #          rank.append(r[0])

        after_filtered = []
        for i in word:
                if i not in after_filtered:
                    after_filtered.append(i)
        for x in range(len(after_filtered)):
            for y in range(len(after_filtered) - x - 1):
                if after_filtered[y][1] < after_filtered[y+1][1]:
                    after_filtered[y], after_filtered[y+1] = after_filtered[y+1], after_filtered[y]
        # for i, r in enumerate(after_filtered):
        #     # if i < 2:
        #         rank.append(r[0])

        rank = []
        for i, r in enumerate(after_filtered):
            if i < 10:
              rank.append(r[0])
            # if r[1] > 1.5:
            # rank.append(r[0])
            # rank.append({r[0], r[1]})

        return rank
