"""Phase 2 models written from scratch (NumPy + scikit-learn base classes).

Clustering:   FuzzyCMeans, SOM
Classifiers:  RBFNetwork, LVQ1, ANFIS (first-order Sugeno, scatter partition), ElmanNet (feedback MLP)
Tuning:       pso_search, ga_search, random_search, MetaTuned (nested hyperparameter search wrapper)

Every classifier follows the scikit-learn API (fit / predict_proba / predict), so it can sit at the end of a Pipeline.
"""
import time
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


# ----------------------------------------------------------------------------- clustering
class FuzzyCMeans:
    """Bezdek fuzzy c-means. U[i, k] is the membership of point i in cluster k (rows sum to 1)."""

    def __init__(self, n_clusters=2, m=2.0, max_iter=300, tol=1e-6, random_state=0):
        self.n_clusters, self.m, self.max_iter, self.tol, self.random_state = n_clusters, m, max_iter, tol, random_state

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        U = rng.dirichlet(np.ones(self.n_clusters), size=len(X))
        self.objective_ = []
        for it in range(self.max_iter):
            Um = U ** self.m
            C = Um.T @ X / Um.sum(0)[:, None]
            D = np.maximum(((X[:, None, :] - C[None]) ** 2).sum(-1), 1e-12)          # squared distances
            U_new = 1.0 / (D ** (1 / (self.m - 1)) * (1.0 / D ** (1 / (self.m - 1))).sum(1, keepdims=True))
            self.objective_.append(float((U_new ** self.m * D).sum()))
            if np.abs(U_new - U).max() < self.tol:
                U = U_new
                break
            U = U_new
        self.centers_, self.u_, self.n_iter_ = C, U, it + 1
        self.labels_ = U.argmax(1)
        return self

    def fuzzy_partition_coefficient(self):
        return float((self.u_ ** 2).sum() / len(self.u_))


class SOM:
    """Kohonen self-organizing map on a rows x cols grid (competitive learning with a shrinking Gaussian neighbourhood).
    After training, the map units are grouped into n_clusters with k-means, giving each patient a cluster label."""

    def __init__(self, rows=8, cols=8, epochs=30, lr0=0.5, sigma0=None, n_clusters=2, random_state=0):
        self.rows, self.cols, self.epochs, self.lr0, self.sigma0 = rows, cols, epochs, lr0, sigma0
        self.n_clusters, self.random_state = n_clusters, random_state

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        grid = np.array([(r, c) for r in range(self.rows) for c in range(self.cols)], float)
        W = X[rng.choice(len(X), len(grid), replace=len(X) < len(grid))].copy()
        sigma0 = self.sigma0 or max(self.rows, self.cols) / 2
        T = self.epochs * len(X); t = 0
        self.qe_ = []
        for ep in range(self.epochs):
            for i in rng.permutation(len(X)):
                frac = t / T
                lr, sig = self.lr0 * (1 - frac) + 0.01, sigma0 * (1 - frac) + 0.5
                bmu = np.argmin(((W - X[i]) ** 2).sum(1))
                h = np.exp(-((grid - grid[bmu]) ** 2).sum(1) / (2 * sig ** 2))
                W += lr * h[:, None] * (X[i] - W)
                t += 1
            self.qe_.append(float(np.sqrt(((X[:, None] - W[None]) ** 2).sum(-1)).min(1).mean()))
        self.weights_, self.grid_ = W, grid
        self.bmu_ = self.transform(X)
        self.unit_labels_ = KMeans(self.n_clusters, n_init=20, random_state=self.random_state).fit_predict(W)
        self.labels_ = self.unit_labels_[self.bmu_]
        return self

    def transform(self, X):
        return np.argmin(((np.asarray(X, float)[:, None] - self.weights_[None]) ** 2).sum(-1), axis=1)


# ----------------------------------------------------------------------------- classifiers
def _check_y(y):
    y = np.asarray(y).astype(int)
    return y


class RBFNetwork(BaseEstimator, ClassifierMixin):
    """Radial-basis-function network: k-means centres -> Gaussian hidden layer -> logistic output layer.
    width multiplies the mean distance from each centre to its nearest other centre; C is the output-layer
    inverse regularization."""

    def __init__(self, n_centers=20, width=1.0, C=1.0, random_state=0):
        self.n_centers, self.width, self.C, self.random_state = n_centers, width, C, random_state

    def _phi(self, X):
        d2 = ((np.asarray(X, float)[:, None, :] - self.centers_[None]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * self.sigma_ ** 2))

    def fit(self, X, y):
        X, y = np.asarray(X, float), _check_y(y)
        k = int(round(self.n_centers))
        self.centers_ = KMeans(k, n_init=4, random_state=self.random_state).fit(X).cluster_centers_
        D = np.sqrt(((self.centers_[:, None] - self.centers_[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        self.sigma_ = self.width * (D.min(1).mean() if k > 1 else 1.0)
        self.out_ = LogisticRegression(C=self.C, max_iter=2000).fit(self._phi(X), y)
        self.classes_ = self.out_.classes_
        return self

    def predict_proba(self, X):
        return self.out_.predict_proba(self._phi(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class LVQ1(BaseEstimator, ClassifierMixin):
    """Kohonen LVQ1 (competitive learning). Prototypes start at per-class k-means centres; the winning prototype moves
    toward a sample of its own class and away from a sample of the other class. Learning rate decays linearly.
    The score for ROC-AUC is mu = (d0 - d1) / (d0 + d1) mapped to [0, 1], where dk is the distance to the nearest
    prototype of class k (the relative-distance score used by GLVQ)."""

    def __init__(self, n_prototypes=3, lr=0.05, epochs=30, random_state=0):
        self.n_prototypes, self.lr, self.epochs, self.random_state = n_prototypes, lr, epochs, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), _check_y(y)
        rng = np.random.default_rng(self.random_state)
        k = max(1, int(round(self.n_prototypes)))
        P, L = [], []
        for c in (0, 1):
            Xc = X[y == c]
            kc = min(k, len(Xc))
            P.append(KMeans(kc, n_init=4, random_state=self.random_state).fit(Xc).cluster_centers_); L += [c] * kc
        P, L = np.vstack(P), np.array(L)
        n_steps = int(round(self.epochs)) * len(X); t = 0
        for _ in range(int(round(self.epochs))):
            for i in rng.permutation(len(X)):
                a = self.lr * (1 - t / n_steps); t += 1
                w = np.argmin(((P - X[i]) ** 2).sum(1))
                P[w] += (a if L[w] == y[i] else -a) * (X[i] - P[w])
        self.prototypes_, self.proto_labels_, self.classes_ = P, L, np.array([0, 1])
        return self

    def _d(self, X):
        D = np.sqrt(((np.asarray(X, float)[:, None] - self.prototypes_[None]) ** 2).sum(-1))
        return D[:, self.proto_labels_ == 0].min(1), D[:, self.proto_labels_ == 1].min(1)

    def predict_proba(self, X):
        d0, d1 = self._d(X)
        p1 = 0.5 * (1 + (d0 - d1) / (d0 + d1 + 1e-12))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        d0, d1 = self._d(X)
        return (d1 < d0).astype(int)


class ANFIS(BaseEstimator, ClassifierMixin):
    """First-order Takagi-Sugeno ANFIS with a scatter (clustered) rule base.

    Layer 1-2: rule r fires w_r = prod_d exp(-(x_d - c_rd)^2 / (2 s_rd^2)), computed in the log domain.
    Layer 3:   normalized firing  wbar_r = w_r / sum_q w_q.
    Layer 4-5: output y = sum_r wbar_r (a_r . x + b_r).
    Hybrid learning (Jang 1993): each epoch the consequent parameters (a, b) are solved by ridge least squares with the
    premise fixed, then the premise parameters (c, s) take one Adam step on the mean squared error.
    Rule centres start at k-means centres; widths at the per-dimension spread of each cluster.
    The 0/1 target is regressed; predict_proba clips y to [0, 1]."""

    def __init__(self, n_rules=6, epochs=60, lr=0.02, ridge=1e-2, random_state=0):
        self.n_rules, self.epochs, self.lr, self.ridge, self.random_state = n_rules, epochs, lr, ridge, random_state

    def _wbar(self, X):
        z = -(((X[:, None, :] - self.c_[None]) ** 2) / (2 * self.s_[None] ** 2)).sum(-1)   # log firing, n x R
        z -= z.max(1, keepdims=True)
        w = np.exp(z)
        return w / w.sum(1, keepdims=True)

    def _design(self, X, wb):
        Xa = np.column_stack([X, np.ones(len(X))])                                       # n x (d+1)
        return (wb[:, :, None] * Xa[:, None, :]).reshape(len(X), -1), Xa

    def _solve_consequents(self, X, y, wb):
        A, _ = self._design(X, wb)
        G = A.T @ A + self.ridge * np.eye(A.shape[1])
        self.theta_ = np.linalg.solve(G, A.T @ y).reshape(self.R_, -1)                   # R x (d+1)

    def fit(self, X, y):
        X, y = np.asarray(X, float), _check_y(y).astype(float)
        self.R_ = R = max(2, int(round(self.n_rules)))
        km = KMeans(R, n_init=4, random_state=self.random_state).fit(X)
        self.c_ = km.cluster_centers_.copy()
        glob = X.std(0) + 1e-3
        self.s_ = np.array([X[km.labels_ == r].std(0) if (km.labels_ == r).sum() > 2 else glob for r in range(R)]) + 0.1 * glob
        m = {'c': np.zeros_like(self.c_), 's': np.zeros_like(self.s_)}; v = {'c': np.zeros_like(self.c_), 's': np.zeros_like(self.s_)}
        self.loss_ = []
        for ep in range(1, int(round(self.epochs)) + 1):
            wb = self._wbar(X)
            self._solve_consequents(X, y, wb)
            _, Xa = self._design(X, wb)
            f = Xa @ self.theta_.T                                                       # rule outputs n x R
            out = (wb * f).sum(1)
            err = out - y
            self.loss_.append(float((err ** 2).mean()))
            g_logw = (2 * err / len(X))[:, None] * wb * (f - out[:, None])               # dL/dlog w_r
            diff = X[:, None, :] - self.c_[None]
            grads = {'c': (g_logw[:, :, None] * diff / self.s_[None] ** 2).sum(0),
                     's': (g_logw[:, :, None] * diff ** 2 / self.s_[None] ** 3).sum(0)}
            for k, P in (('c', self.c_), ('s', self.s_)):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]; v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                P -= self.lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(v[k] / (1 - 0.999 ** ep)) + 1e-8)
            self.s_ = np.maximum(self.s_, 1e-2)
        self._solve_consequents(X, y, self._wbar(X))
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        X = np.asarray(X, float)
        wb = self._wbar(X)
        _, Xa = self._design(X, wb)
        return (wb * (Xa @ self.theta_.T)).sum(1)

    def predict_proba(self, X):
        p = np.clip(self.decision_function(X), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) >= 0.5).astype(int)


class ElmanNet(BaseEstimator, ClassifierMixin):
    """Feedback (recurrent) MLP of Elman type for static inputs. The hidden layer feeds back into itself for T steps:
        h_0 = 0,   h_t = tanh(W x + U h_{t-1} + b),   p = sigmoid(v . h_T + c)
    Trained by back-propagation through time with full-batch Adam on binary cross-entropy plus L2 (alpha).
    T = 1 reduces it to a one-hidden-layer feedforward MLP."""

    def __init__(self, hidden=16, T=3, epochs=400, lr=0.01, alpha=1e-3, random_state=0):
        self.hidden, self.T, self.epochs, self.lr, self.alpha, self.random_state = hidden, T, epochs, lr, alpha, random_state

    def _forward(self, X):
        H = [np.zeros((len(X), self.H_))]
        pre_x = X @ self.p_['W'].T + self.p_['b']
        for _ in range(self.T):
            H.append(np.tanh(pre_x + H[-1] @ self.p_['U'].T))
        z = H[-1] @ self.p_['v'] + self.p_['c']
        return H, 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X, y):
        X, y = np.asarray(X, float), _check_y(y).astype(float)
        rng = np.random.default_rng(self.random_state)
        self.H_ = H = int(round(self.hidden)); d = X.shape[1]
        self.p_ = {'W': rng.normal(0, 1 / np.sqrt(d), (H, d)), 'U': rng.normal(0, 0.5 / np.sqrt(H), (H, H)),
                   'b': np.zeros(H), 'v': rng.normal(0, 1 / np.sqrt(H), H), 'c': np.zeros(1)}
        m = {k: np.zeros_like(v) for k, v in self.p_.items()}; s = {k: np.zeros_like(v) for k, v in self.p_.items()}
        n = len(X); self.loss_ = []
        for ep in range(1, int(round(self.epochs)) + 1):
            Hs, p = self._forward(X)
            self.loss_.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
            dz = (p - y) / n
            g = {'v': Hs[-1].T @ dz + self.alpha * self.p_['v'], 'c': np.array([dz.sum()]),
                 'W': np.zeros_like(self.p_['W']), 'U': np.zeros_like(self.p_['U']), 'b': np.zeros(H)}
            dh = np.outer(dz, self.p_['v'])
            for t in range(self.T, 0, -1):                                              # BPTT
                da = dh * (1 - Hs[t] ** 2)
                g['W'] += da.T @ X; g['b'] += da.sum(0); g['U'] += da.T @ Hs[t - 1]
                dh = da @ self.p_['U']
            g['W'] += self.alpha * self.p_['W']; g['U'] += self.alpha * self.p_['U']
            for k in self.p_:
                m[k] = 0.9 * m[k] + 0.1 * g[k]; s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                self.p_[k] = self.p_[k] - self.lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(s[k] / (1 - 0.999 ** ep)) + 1e-8)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self._forward(np.asarray(X, float))[1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ----------------------------------------------------------------------------- hyperparameter search
class Space:
    """Box search space. Each entry: name -> (low, high, kind) with kind in {'float', 'log', 'int'}.
    Search runs in the unit cube [0, 1]^d; decode() maps a point to hyperparameters."""

    def __init__(self, spec):
        self.spec = spec; self.names = list(spec)

    def decode(self, u):
        out = {}
        for x, (name, (lo, hi, kind)) in zip(np.clip(u, 0, 1), self.spec.items()):
            if kind == 'log':
                out[name] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
            elif kind == 'int':
                out[name] = int(round(lo + x * (hi - lo)))
            else:
                out[name] = float(lo + x * (hi - lo))
        return out


class _Objective:
    def __init__(self, f, space):
        self.f, self.space, self.cache, self.history = f, space, {}, []

    def __call__(self, u):
        params = self.space.decode(u)
        key = tuple(sorted((k, round(v, 6) if isinstance(v, float) else v) for k, v in params.items()))
        if key not in self.cache:
            self.cache[key] = self.f(params)
        val = self.cache[key]
        best = max(self.history[-1][1] if self.history else -np.inf, val)
        self.history.append((val, best, params))
        return val


def pso_search(f, space, n_particles=8, n_iter=6, w=0.729, c1=1.49445, c2=1.49445, seed=0):
    """Continuous PSO (constriction coefficients) maximizing f(params). Budget = n_particles * n_iter evaluations."""
    rng = np.random.default_rng(seed); d = len(space.names); obj = _Objective(f, space)
    X = rng.random((n_particles, d)); V = rng.uniform(-0.2, 0.2, (n_particles, d))
    fx = np.array([obj(x) for x in X]); P, fp = X.copy(), fx.copy(); g = P[fp.argmax()].copy()
    for _ in range(n_iter - 1):
        r1, r2 = rng.random((n_particles, d)), rng.random((n_particles, d))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -0.3, 0.3)
        X = np.clip(X + V, 0, 1)
        fx = np.array([obj(x) for x in X])
        better = fx > fp; P[better], fp[better] = X[better], fx[better]; g = P[fp.argmax()].copy()
    return space.decode(g), float(fp.max()), obj


def ga_search(f, space, pop_size=8, n_gen=6, cx_rate=0.9, mut_sd=0.15, alpha=0.3, seed=0):
    """Real-coded GA maximizing f(params): 2-way tournament, BLX-alpha crossover, Gaussian mutation, elitism of one."""
    rng = np.random.default_rng(seed); d = len(space.names); obj = _Objective(f, space)
    pop = rng.random((pop_size, d)); fit = np.array([obj(x) for x in pop])
    for _ in range(n_gen - 1):
        def tour():
            i, j = rng.choice(pop_size, 2, replace=False); return pop[i] if fit[i] >= fit[j] else pop[j]
        kids = [pop[fit.argmax()].copy()]
        while len(kids) < pop_size:
            a, b = tour(), tour()
            if rng.random() < cx_rate:
                lo, hi = np.minimum(a, b), np.maximum(a, b); span = hi - lo
                child = rng.uniform(lo - alpha * span, hi + alpha * span)
            else:
                child = a.copy()
            mask = rng.random(d) < 1 / d
            child = np.clip(child + mask * rng.normal(0, mut_sd, d), 0, 1)
            kids.append(child)
        pop = np.array(kids); fit = np.array([obj(x) for x in pop])
    return space.decode(pop[fit.argmax()]), float(fit.max()), obj


def random_search(f, space, budget=48, seed=0):
    rng = np.random.default_rng(seed); obj = _Objective(f, space)
    U = rng.random((budget, len(space.names))); vals = np.array([obj(u) for u in U])
    return space.decode(U[vals.argmax()]), float(vals.max()), obj


def inner_auc(estimator, params, X, y, cv):
    s = []
    for tr, va in cv.split(X, y):
        m = clone(estimator).set_params(**params).fit(X[tr], y[tr])
        s.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
    return float(np.mean(s))


class MetaTuned(BaseEstimator, ClassifierMixin):
    """Nested hyperparameter search: on the data passed to fit(), search the space with PSO, GA, random search or keep
    the defaults ('none'), scoring each candidate by inner stratified k-fold ROC-AUC; refit the best on all of it."""

    def __init__(self, estimator=None, space=None, method='pso', budget=48, inner_folds=3, seed=0):
        self.estimator, self.space, self.method, self.budget, self.inner_folds, self.seed = estimator, space, method, budget, inner_folds, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), _check_y(y)
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=7)
        f = lambda params: inner_auc(self.estimator, params, X, y, cv)
        t0 = time.perf_counter()
        if self.method == 'none':
            self.best_params_, self.best_score_, self.search_ = {}, np.nan, None
        else:
            side = int(np.sqrt(self.budget))
            if self.method == 'pso':
                self.best_params_, self.best_score_, self.search_ = pso_search(f, self.space, n_particles=side, n_iter=self.budget // side, seed=self.seed)
            elif self.method == 'ga':
                self.best_params_, self.best_score_, self.search_ = ga_search(f, self.space, pop_size=side, n_gen=self.budget // side, seed=self.seed)
            else:
                self.best_params_, self.best_score_, self.search_ = random_search(f, self.space, budget=self.budget, seed=self.seed)
        self.search_seconds_ = time.perf_counter() - t0
        self.model_ = clone(self.estimator).set_params(**self.best_params_).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class MLPNet(BaseEstimator, ClassifierMixin):
    """Feedforward MLP (scikit-learn MLPClassifier) with one hidden layer whose width is an integer hyperparameter,
    so the metaheuristic tuners can search it like any other number."""

    def __init__(self, hidden=16, alpha=1e-4, learning_rate_init=1e-3, random_state=0):
        self.hidden, self.alpha, self.learning_rate_init, self.random_state = hidden, alpha, learning_rate_init, random_state

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        self.net_ = MLPClassifier((int(round(self.hidden)),), alpha=self.alpha, learning_rate_init=self.learning_rate_init,
                                  max_iter=600, early_stopping=True, random_state=self.random_state).fit(X, _check_y(y))
        self.classes_ = self.net_.classes_
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(X)

    def predict(self, X):
        return self.net_.predict(X)
