"""Small numpy-only Gaussian process, used automatically when scikit-learn cannot be loaded
(for example when a Windows Application Control policy blocks its compiled files).

Model: y ~ amp * RBF(length_scale) + white noise, with the target standardised first, exactly like
scikit-learn's GaussianProcessRegressor(normalize_y=True). With fixed settings it reproduces
scikit-learn's predictions; with optimize=True it picks length scale, amplitude and noise by
maximising the log marginal likelihood over a grid (scikit-learn uses a gradient optimiser with
restarts), so results can differ slightly in the last digits."""
import numpy as np

LS_GRID = np.geomspace(0.05, 1.0, 14)
AMP_GRID = np.geomspace(0.01, 100.0, 9)
NOISE_GRID = np.geomspace(1e-3, 1.0, 7)
JITTER = 1e-10


class _Kernel:
    theta = None          # present only so code written for scikit-learn's kernel_.theta keeps working


class LiteGP:
    def __init__(self, length_scale=0.3, optimize=True, amp=1.0, noise=0.05):
        self.length_scale, self.optimize, self.amp, self.noise = length_scale, optimize, amp, noise
        self.kernel_ = _Kernel()
        self._lml = None

    @staticmethod
    def _sqdist(A, B):
        return np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0)

    @staticmethod
    def _lml_from_chol(L, yn):
        a = np.linalg.solve(L.T, np.linalg.solve(L, yn))
        return float(-0.5 * yn @ a - np.log(np.diag(L)).sum() - 0.5 * len(yn) * np.log(2 * np.pi)), a

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.X = X
        self.y_mean = float(y.mean())
        s = float(y.std())
        self.y_std = s if s > 1e-12 else 1.0
        yn = (y - self.y_mean) / self.y_std
        D2 = self._sqdist(X, X)
        n = len(y)
        if self.optimize:
            best = None
            for ls in LS_GRID:
                R = np.exp(-D2 / (2 * ls ** 2))
                for amp in AMP_GRID:
                    for noise in NOISE_GRID:
                        K = amp * R + (noise + JITTER) * np.eye(n)
                        try:
                            L = np.linalg.cholesky(K)
                        except np.linalg.LinAlgError:
                            continue
                        lml, _ = self._lml_from_chol(L, yn)
                        if best is None or lml > best[0]:
                            best = (lml, ls, amp, noise)
            _, self.length_scale, self.amp, self.noise = best
        K = self.amp * np.exp(-D2 / (2 * self.length_scale ** 2)) + (self.noise + JITTER) * np.eye(n)
        self._L = np.linalg.cholesky(K)
        self._lml, self._alpha = self._lml_from_chol(self._L, yn)
        return self

    def predict(self, Xs, return_std=False):
        Xs = np.asarray(Xs, float)
        Ks = self.amp * np.exp(-self._sqdist(Xs, self.X) / (2 * self.length_scale ** 2))
        mean = Ks @ self._alpha * self.y_std + self.y_mean
        if not return_std:
            return mean
        v = np.linalg.solve(self._L, Ks.T)
        var = np.maximum(self.amp + self.noise - (v ** 2).sum(0), 0.0)   # like scikit-learn: includes the noise term
        return mean, np.sqrt(var) * self.y_std

    def log_marginal_likelihood(self, theta=None):
        return self._lml
