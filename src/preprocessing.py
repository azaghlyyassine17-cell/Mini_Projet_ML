import re

def tokenizer(text):
    """
    Convertir le texte en minuscules et extraire les mots
    contenant au moins deux lettres.
    """
    text = text.lower()
    tokens = re.findall(r"\b[a-z]{2,}\b", text)
    return tokens

# Liste des stop words anglais
STOP_WORDS = {
    "the", "is", "a", "an", "to", "of", "and", "in",
    "on", "for", "with", "at", "by", "from", "as",
    "was", "were", "are", "am", "be", "been", "being",
    "it", "its", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "me",
    "my", "your", "his", "her", "our", "their",
    "do", "does", "did", "not", "but", "or", "if",
    "so", "than", "then", "too", "very", "just",
    "have", "has", "had", "can", "could", "would",
    "should", "will", "shall", "may", "might",
    "what", "which", "who", "when", "where", "why",
    "how", "there", "here", "about", "into", "out",
    "up", "down", "over", "under", "again","don",
    "doesn", "didn", "isn", "aren",
    "wasn", "weren", "haven", "hasn",
    "hadn", "couldn", "wouldn", "shouldn"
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

def build_vocabulary(documents):
    """
    Construire le vocabulaire à partir d'une liste de documents tokenisés.
    """
    vocabulary = set()

    for tokens in documents:
        for word in tokens:
            vocabulary.add(word)
    return sorted(vocabulary)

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