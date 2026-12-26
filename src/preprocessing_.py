import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def tokenizer(text):
    """
    Convertir le texte en minuscules, supprimer les e-mails et les URL,
    puis extraire les mots contenant au moins deux lettres.
    """
    text = re.sub(r"\S+@\S+|https?://\S+|www\.\S+", " ", text.lower())
    return re.findall(r"\b[a-z]{2,}\b", text)

# Liste des stop words anglais (scikit-learn + restes de contractions)
STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "don", "doesn", "didn", "isn", "aren", "wasn", "weren",
    "haven", "hasn", "hadn", "couldn", "wouldn", "shouldn"
}
def remove_stopwords(tokens):
    """
    Supprimer les stop words d'une liste de tokens.
    """
    filtered_tokens = []
    for word in tokens:
        if word not in STOP_WORDS:
            filtered_tokens.append(word)
    return filtered_tokens

def build_vocabulary(documents, min_df=2):
    """
    Construire le vocabulaire : mots présents dans au moins min_df documents.
    """
    df = document_frequency(documents)
    return sorted(word for word, n in df.items() if n >= min_df)

def document_frequency(documents):
    """
    Calculer le nombre de documents contenant chaque mot.
    """

    df = {}

    for tokens in documents:
        for word in set(tokens):

            if word in df:
                df[word] += 1
            else:
                df[word] = 1

    return df
def unknown_words(documents, vocabulary):
    """
    Identifier les mots présents dans les documents
    mais absents du vocabulaire.
    """
    unknown = set()

    for document in documents:
        for word in document:
            if word not in vocabulary:
                unknown.add(word)

    return unknown
