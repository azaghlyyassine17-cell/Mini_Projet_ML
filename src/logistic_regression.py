import numpy as np

def softmax(scores):
    """
    Calculer les probabilités des différentes classes.
    """
    scores = scores - np.max(scores, axis=1, keepdims=True)

    exp_scores = np.exp(scores)

    probabilities = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    return probabilities

def compute_loss(X, y, W, b, lambda_reg):
    """
    Calculer la Cross-Entropy Loss avec régularisation L2.
    """

    scores = X @ W + b

    probabilities = softmax(scores)

    n_samples = X.shape[0]

    correct_class_probs = probabilities[
        np.arange(n_samples), y
    ]

    epsilon = 1e-15

    data_loss = -np.mean(
        np.log(correct_class_probs + epsilon)
    )

    l2_penalty = (lambda_reg / 2) * np.sum(W ** 2)

    loss = data_loss + l2_penalty

    return loss

def compute_gradient(X, y, W, b, lambda_reg):
    """
    Calculer les gradients de W et b.
    """

    n_samples = X.shape[0]

    scores = X @ W + b

    probabilities = softmax(scores)

    # Gradient de la Cross-Entropy
    errors = probabilities.copy()
    errors[np.arange(n_samples), y] -= 1
    errors /= n_samples

    # Gradient de W
    dW = X.T @ errors + lambda_reg * W

    # Gradient de b
    db = np.sum(errors, axis=0)

    return dW, db

def fit(X, y, learning_rate=0.1, n_iterations=1000,
        lambda_reg=0.01):

    y = np.asarray(y).ravel()

    n_samples, n_features = X.shape

    # Vérification des dimensions
    if len(y) != n_samples:
        raise ValueError("X et y n'ont pas le même nombre d'échantillons.")

    # Vérification des labels
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Les labels doivent être des entiers.")

    classes = np.unique(y)
    n_classes = len(classes)

    if not np.array_equal(classes, np.arange(n_classes)):
        raise ValueError("Les classes doivent être codées de 0 à C-1.")

    # Vérification des hyperparamètres
    if learning_rate <= 0:
        raise ValueError("learning_rate doit être positif.")

    if n_iterations <= 0:
        raise ValueError("n_iterations doit être positif.")

    if lambda_reg < 0:
        raise ValueError("lambda_reg ne peut pas être négatif.")

    # Initialisation
    W = np.zeros((n_features, n_classes))
    b = np.zeros(n_classes)

    losses = []

    for iteration in range(n_iterations):

        dW, db = compute_gradient(
            X, y, W, b, lambda_reg
        )

        W -= learning_rate * dW
        b -= learning_rate * db

        loss = compute_loss(
            X, y, W, b, lambda_reg
        )

        losses.append(loss)

    return W, b, losses

def predict_proba(X, W, b):
    """
    Calculer les probabilités prédites pour chaque classe.
    """

    scores = X @ W + b

    probabilities = softmax(scores)

    return probabilities

def predict(X, W, b):
    """
    Prédire la classe de chaque document.
    """

    probabilities = predict_proba(X, W, b)

    predictions = np.argmax(probabilities, axis=1)

    return predictions