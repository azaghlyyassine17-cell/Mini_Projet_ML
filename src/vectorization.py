
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix


def count_vectorize(documents, vocabulary):
    # Associer chaque mot à sa colonne
    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    rows, cols, values = [], [], []

    for i, document in enumerate(documents):
        for word, count in Counter(document).items():
            if word in word_to_index:
                rows.append(i)
                cols.append(word_to_index[word])
                values.append(count)

    return csr_matrix(
        (values, (rows, cols)),
        shape=(len(documents), len(vocabulary)),
        dtype="int64"
    )


def fit_idf(documents, vocabulary):
    """
    Calculer IDF uniquement à partir des documents Train.
    """

    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    n_documents = len(documents)
    n_features = len(vocabulary)

    df = np.zeros(n_features)

    for document in documents:
        for word in set(document):
            if word in word_to_index:
                df[word_to_index[word]] += 1

    idf = np.log(
        (1 + n_documents) / (1 + df)
    ) + 1

    return idf


def tf_idf_transform(documents, vocabulary, idf):
    """
    Transformer les documents en matrice TF-IDF
    en utilisant les valeurs IDF déjà calculées.
    """

    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    n_documents = len(documents)
    n_features = len(vocabulary)

    rows, cols, values = [], [], []

    for i, document in enumerate(documents):
        counts = Counter(document)

        for word, count in counts.items():
            if word in word_to_index:
                j = word_to_index[word]

                tf_idf = count * idf[j]

                rows.append(i)
                cols.append(j)
                values.append(tf_idf)

    return csr_matrix(
        (values, (rows, cols)),
        shape=(n_documents, n_features),
        dtype=float
    )
