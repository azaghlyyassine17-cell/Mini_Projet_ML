import numpy as np


def class_priors(y):
    """Calculer la probabilité a priori de chaque classe."""
    classes, counts = np.unique(y, return_counts=True)
    priors = counts / len(y)

    return classes, priors


# Nouvelle fonction : après class_priors()
def word_likelihoods(X, y, alpha=1.0):
    """
    Calculer les probabilités conditionnelles des mots
    pour chaque classe avec le lissage de Laplace.
    """

    classes = np.unique(y)
    n_features = X.shape[1]

    likelihoods = []

    for classe in classes:
        X_class = X[y == classe]

        word_counts = np.asarray(X_class.sum(axis=0)).ravel()
        total_words = word_counts.sum()

        probabilities = (
            word_counts + alpha
        ) / (
            total_words + alpha * n_features
        )

        likelihoods.append(probabilities)

    return np.array(likelihoods)


def fit(X, y, alpha=1.0):
    """
    Entraîner le modèle Multinomial Naive Bayes.
    """

    # Calcul des probabilités a priori
    classes, priors = class_priors(y)

    # Calcul des probabilités conditionnelles
    likelihoods = word_likelihoods(X, y, alpha)

    return classes, priors, likelihoods


def predict(X, classes, priors, likelihoods):
    """
    Prédire la classe de chaque document
    avec Multinomial Naive Bayes.
    """

    log_priors = np.log(priors)
    log_likelihoods = np.log(likelihoods)

    # Calcul des scores pour chaque document et chaque classe
    scores = X @ log_likelihoods.T + log_priors

    # Sélection de la classe ayant le score maximal
    predictions = classes[np.asarray(scores).argmax(axis=1)]

    return predictions

