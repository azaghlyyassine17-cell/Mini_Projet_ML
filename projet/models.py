"""
models.py : implémentations FROM SCRATCH (NumPy / SciPy sparse uniquement)
=======================================================================
 - MultinomialNB      : Naive Bayes multinomial avec lissage additif (Dirichlet symétrique)
 - SoftmaxRegression  : régression logistique multinomiale L2, résolue par L-BFGS écrit à la main
 - utilitaires        : log-sum-exp stable, softmax, métriques de calibration, taille mémoire

Aucune classe de scikit-learn n'est utilisée ici (sklearn ne sert que dans le notebook
pour la vectorisation et comme modèle de RÉFÉRENCE pour vérifier ces implémentations).
"""
import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- #
# Utilitaires numériques
# --------------------------------------------------------------------------- #
def logsumexp(A, axis=1):
    """log(sum(exp(A))) stable : on soustrait le maximum de chaque ligne."""
    A = np.asarray(A, dtype=float)
    m = A.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.exp(A - m).sum(axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def softmax(A):
    """softmax ligne par ligne, stable."""
    return np.exp(A - logsumexp(A, axis=1)[:, None])


def encode_labels(y, classes=None):
    """Renvoie (classes, indices 0..C-1)."""
    y = np.asarray(y)
    if classes is None:
        classes = np.unique(y)
    idx = np.searchsorted(classes, y)
    return classes, idx


def one_hot_sparse(y_idx, n_classes):
    """Matrice indicatrice creuse Y (n x C) : Y[i, y_i] = 1."""
    n = len(y_idx)
    return sp.csr_matrix((np.ones(n), (np.arange(n), y_idx)), shape=(n, n_classes))


def matrix_nbytes(X):
    """Stockage réel (octets) d'une matrice creuse CSR : data + indices + indptr."""
    X = X.tocsr()
    return X.data.nbytes + X.indices.nbytes + X.indptr.nbytes


# --------------------------------------------------------------------------- #
# Estimateurs de Dirichlet (pour la partie théorique)
# --------------------------------------------------------------------------- #
def dirichlet_posterior_mean(counts, alpha):
    """Moyenne a posteriori d'un Dirichlet(alpha,...,alpha) mis à jour par des comptages.
    theta_j = (N_j + alpha) / (sum N + alpha V)  -> lissage additif (Laplace si alpha=1)."""
    counts = np.asarray(counts, dtype=float)
    V = counts.shape[-1]
    return (counts + alpha) / (counts.sum(-1, keepdims=True) + alpha * V)


def dirichlet_map(counts, alpha):
    """Mode a posteriori (MAP), défini pour alpha >= 1 :
    theta_j = (N_j + alpha - 1) / (sum N + V (alpha - 1))."""
    counts = np.asarray(counts, dtype=float)
    V = counts.shape[-1]
    if alpha < 1:
        raise ValueError("Le MAP du Dirichlet symétrique n'est défini (intérieur du simplexe) que pour alpha >= 1.")
    return (counts + alpha - 1) / (counts.sum(-1, keepdims=True) + V * (alpha - 1))


# --------------------------------------------------------------------------- #
# Naive Bayes multinomial
# --------------------------------------------------------------------------- #
class MultinomialNB:
    """
    delta_c(x) = log pi_c + sum_j x_j log theta_cj
    theta_cj   = (N_cj + alpha) / (sum_v N_cv + alpha V)

    Statistiques suffisantes : N_cj = (Y^T X)_{cj} calculé par un produit de matrices creuses.
    Coût de fit  : O(nnz(X) + C V)      Coût de predict : O(nnz(X) C)
    """

    def __init__(self, alpha=1.0, fit_prior=True):
        if alpha <= 0:
            raise ValueError("alpha doit être > 0")
        self.alpha = alpha
        self.fit_prior = fit_prior

    def fit(self, X, y):
        X = sp.csr_matrix(X)
        self.classes_, yi = encode_labels(y)
        n, V = X.shape
        C = len(self.classes_)
        Y = one_hot_sparse(yi, C)
        self.class_count_ = np.asarray(Y.sum(axis=0)).ravel()
        self.feature_count_ = (Y.T @ X).toarray()                    # N_cj  (C x V)
        smoothed = self.feature_count_ + self.alpha                  # N_cj + alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / n)
        else:
            self.class_log_prior_ = np.full(C, -np.log(C))
        return self

    def joint_log_likelihood(self, X):
        """delta_c(x) pour chaque document (matrice n x C)."""
        return np.asarray(sp.csr_matrix(X) @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict_log_proba(self, X):
        jll = self.joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

    def class_term_scores(self):
        """Contribution de chaque mot à la classe c, relativement à la moyenne des autres classes :
        S_cj = log theta_cj - mean_{d != c} log theta_dj.  (C x V)"""
        L = self.feature_log_prob_
        C = L.shape[0]
        return L - (L.sum(axis=0, keepdims=True) - L) / (C - 1)


# --------------------------------------------------------------------------- #
# L-BFGS écrit à la main (récursion à deux boucles + recherche linéaire d'Armijo)
# --------------------------------------------------------------------------- #
def lbfgs(fun, x0, max_iter=300, tol=1e-6, memory=10, ftol=1e-12, max_backtrack=40):
    """Minimise fun(x) -> (f, grad). Arrêt : ||g||_inf <= tol, ou décroissance relative < ftol."""
    x = x0.copy()
    f, g = fun(x)
    S, Y = [], []
    history = [f]
    n_iter = 0
    for it in range(max_iter):
        if np.max(np.abs(g)) <= tol:
            break
        # direction : -H g par la récursion à deux boucles
        q = g.copy()
        stack = []
        for s, y in zip(reversed(S), reversed(Y)):
            rho = 1.0 / (y @ s)
            a = rho * (s @ q)
            q -= a * y
            stack.append((a, rho, s, y))
        if S:
            gamma = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            gamma = 1.0 / max(1.0, np.linalg.norm(g))
        r = gamma * q
        for a, rho, s, y in reversed(stack):
            b = rho * (y @ r)
            r += s * (a - b)
        d = -r
        gd = g @ d
        if gd >= 0:                      # sécurité : pas une direction de descente -> gradient
            d, gd = -g, -(g @ g)
            S, Y = [], []
        # recherche linéaire par rebroussement (Armijo)
        t = 1.0
        for _ in range(max_backtrack):
            x_new = x + t * d
            f_new, g_new = fun(x_new)
            if f_new <= f + 1e-4 * t * gd:
                break
            t *= 0.5
        else:
            break                        # échec de la recherche linéaire
        s, y = x_new - x, g_new - g
        if s @ y > 1e-12:                # on ne garde que les paires à courbure positive
            S.append(s)
            Y.append(y)
            if len(S) > memory:
                S.pop(0)
                Y.pop(0)
        rel = (f - f_new) / max(1.0, abs(f))
        x, f, g = x_new, f_new, g_new
        history.append(f)
        n_iter = it + 1
        if rel < ftol:
            break
    return x, f, g, n_iter, history


# --------------------------------------------------------------------------- #
# Régression logistique multinomiale (softmax) régularisée L2
# --------------------------------------------------------------------------- #
class SoftmaxRegression:
    """
    p(c|x) = exp(b_c + w_c^T x) / sum_d exp(b_d + w_d^T x)
    J      = -(1/n) sum_i log p(y_i|x_i) + (lam/2) sum_c ||w_c||^2        (intercepts non pénalisés)

    Gradient (forme matricielle) avec P = softmax(XW + b), Y = indicatrices :
        dJ/dW = X^T (P - Y) / n + lam W          dJ/db = mean_i (P_i - Y_i)
    Les produits X @ W et X^T @ (P - Y) sont des produits creux x dense : O(nnz(X) C).

    Identifiabilité : avec les C classes (sur-paramétrage), J est invariante par W -> W + u 1^T,
    b -> b + beta 1 ; la pénalité L2 sélectionne l'unique solution de somme nulle sur les classes
    (pour W) ; `centered_coef_` donne cette représentation canonique.
    """

    def __init__(self, lam=1e-3, max_iter=300, tol=1e-6, memory=10):
        if lam < 0:
            raise ValueError("lam doit être >= 0")
        self.lam, self.max_iter, self.tol, self.memory = lam, max_iter, tol, memory

    # ---- paramètres <-> vecteur -------------------------------------------------
    @staticmethod
    def _unpack(theta, V, C):
        return theta[:V * C].reshape(V, C), theta[V * C:]

    # ---- objectif et gradient ---------------------------------------------------
    def _obj_grad(self, theta, X, XT, yi, V, C):
        n = X.shape[0]
        W, b = self._unpack(theta, V, C)
        Z = np.asarray(X @ W) + b
        logZ = logsumexp(Z, axis=1)
        nll = np.mean(logZ - Z[np.arange(n), yi])
        P = np.exp(Z - logZ[:, None])
        P[np.arange(n), yi] -= 1.0                       # P - Y
        gW = np.asarray(XT @ P) / n + self.lam * W
        gb = P.mean(axis=0)
        f = nll + 0.5 * self.lam * np.sum(W * W)
        return f, np.concatenate([gW.ravel(), gb])

    def fit(self, X, y):
        X = sp.csr_matrix(X)
        XT = X.T.tocsr()
        self.classes_, yi = encode_labels(y)
        V, C = X.shape[1], len(self.classes_)
        theta0 = np.zeros(V * C + C)
        fun = lambda th: self._obj_grad(th, X, XT, yi, V, C)
        theta, f, g, self.n_iter_, self.loss_history_ = lbfgs(
            fun, theta0, self.max_iter, self.tol, self.memory)
        self.coef_, self.intercept_ = self._unpack(theta, V, C)   # W (V x C), b (C)
        self.coef_ = self.coef_.copy()
        self.intercept_ = self.intercept_.copy()
        self.objective_ = f
        self.grad_inf_norm_ = np.max(np.abs(g))
        return self

    def objective(self, X, y, W=None, b=None):
        """Valeur de J sur (X, y) pour (W, b) donnés (par défaut : paramètres appris).
        Permet de comparer avec un modèle de référence (ex. coef_.T, intercept_ de sklearn)."""
        W = self.coef_ if W is None else W
        b = self.intercept_ if b is None else b
        X = sp.csr_matrix(X)
        _, yi = encode_labels(y, self.classes_)
        Z = np.asarray(X @ W) + b
        return np.mean(logsumexp(Z) - Z[np.arange(X.shape[0]), yi]) + 0.5 * self.lam * np.sum(W * W)

    def gradient_check(self, X, y, n_coords=8, eps=1e-6, seed=0):
        """Erreur relative max entre gradient analytique et différences finies centrées."""
        X = sp.csr_matrix(X)
        XT = X.T.tocsr()
        classes, yi = encode_labels(y)
        V, C = X.shape[1], len(classes)
        rng = np.random.default_rng(seed)
        theta = rng.normal(scale=0.1, size=V * C + C)
        _, g = self._obj_grad(theta, X, XT, yi, V, C)
        errs = []
        for k in rng.choice(theta.size, size=min(n_coords, theta.size), replace=False):
            e = np.zeros_like(theta)
            e[k] = eps
            fp, _ = self._obj_grad(theta + e, X, XT, yi, V, C)
            fm, _ = self._obj_grad(theta - e, X, XT, yi, V, C)
            num = (fp - fm) / (2 * eps)
            errs.append(abs(num - g[k]) / max(1e-12, abs(num) + abs(g[k])))
        return max(errs)

    # ---- prédiction ---------------------------------------------------------------
    def decision_function(self, X):
        return np.asarray(sp.csr_matrix(X) @ self.coef_) + self.intercept_

    def predict_proba(self, X):
        return softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def class_term_scores(self):
        """Poids centrés sur les classes (représentation canonique), forme C x V."""
        return (self.coef_ - self.coef_.mean(axis=1, keepdims=True)).T


# --------------------------------------------------------------------------- #
# Métriques de probabilité / calibration
# --------------------------------------------------------------------------- #
def multiclass_nll(P, y_idx, eps=1e-15):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y_idx)), y_idx], eps, 1.0))))


def multiclass_brier(P, y_idx):
    Y = np.zeros_like(P)
    Y[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def reliability_bins(conf, correct, n_bins=10):
    """Découpe en intervalles de confiance égaux. Renvoie (centres, confiance moy., exactitude, effectifs)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    centers, mconf, acc, cnt = [], [], [], []
    for k in range(n_bins):
        m = which == k
        cnt.append(int(m.sum()))
        centers.append(0.5 * (edges[k] + edges[k + 1]))
        mconf.append(conf[m].mean() if m.any() else np.nan)
        acc.append(correct[m].mean() if m.any() else np.nan)
    return np.array(centers), np.array(mconf), np.array(acc), np.array(cnt)


def expected_calibration_error(conf, correct, n_bins=10):
    _, mconf, acc, cnt = reliability_bins(conf, correct, n_bins)
    m = cnt > 0
    return float(np.sum(cnt[m] / cnt.sum() * np.abs(acc[m] - mconf[m])))


def calibration_metrics(P, y_idx, n_bins=10):
    """ECE (confiance du max), NLL, Brier multiclasse."""
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y_idx).astype(float)
    return {
        "ECE": expected_calibration_error(conf, correct, n_bins),
        "NLL": multiclass_nll(P, y_idx),
        "Brier": multiclass_brier(P, y_idx),
    }


def per_class_ece(P, y_idx, n_bins=10):
    """ECE un-contre-tous pour chaque classe (probabilité P[:, c] vs indicatrice de la classe c)."""
    out = []
    for c in range(P.shape[1]):
        p, t = P[:, c], (y_idx == c).astype(float)
        edges = np.linspace(0, 1, n_bins + 1)
        which = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        e = 0.0
        for k in range(n_bins):
            m = which == k
            if m.any():
                e += m.mean() * abs(t[m].mean() - p[m].mean())
        out.append(float(e))
    return np.array(out)
