"""Links claimed in the section on origins of RAMBU_v5_penjelasan.docx: v5's R2 beside the Granger comparison of errors, the cross-spectrum and entropy (SYNTHETIC series)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rambu_v3 as W3  # noqa: E402
import rambu_v5 as R  # noqa: E402
import v5_weak as H  # noqa: E402
from rambu3 import L, lags  # noqa: E402
from spectral_pilot import CHANNELS, channels  # noqa: E402


def parts(f, k, n=731):
    ret, cov = f(np.random.default_rng([5800, k]), n)
    y, O = np.sign(ret), channels(ret)
    X = np.column_stack([np.ones(n - L), lags(np.stack([O[c][0] for c in CHANNELS] + [y]))])
    Q = np.linalg.qr(X)[0]
    e = y[L:] - Q @ (Q.T @ y[L:])
    F = R.shapes(cov["sent"], 1)
    U = R.clean(F, Q)
    return y[L:], X, Q, e, F, U, float((U.T @ e) @ (U.T @ e) / (e @ e))


def test_granger_same_errors():
    """R2 is the fall of the squared error when the shapes join the past: 1 - RSS1/RSS0, exactly."""
    for k in range(10):
        y, X, Q, e, F, U, r2 = parts(H.hint, k)
        full = np.column_stack([X, F])
        rss = float(((y - full @ np.linalg.lstsq(full, y, rcond=None)[0]) ** 2).sum())
        assert abs(1 - rss / (e @ e) - r2) < 1e-10


def test_cross_spectrum():
    """Mean of the cross-spectrum equals the sum of squared correlations over the lags (Parseval), and R2 is the sum of squared correlations of e with the orthonormal columns."""
    for k in range(10):
        _, _, _, e, _, U, r2 = parts(H.hint, k)
        rho = U.T @ e / np.linalg.norm(e)
        f = np.arange(64) / 64
        G = abs(np.exp(-2j * np.pi * np.outer(f, np.arange(1, len(rho) + 1))) @ rho) ** 2
        assert abs(G.mean() - r2) < 1e-12


def entropy_gap(f, reps=40):
    out = []
    for k in range(reps):
        y, X, _, _, F, _, r2 = parts(f, k)
        t = (y > 0).astype(float)
        a, w = W3.loss(X, t, np.zeros(X.shape[1]))
        b, _ = W3.loss(np.column_stack([X, F]), t, np.zeros(X.shape[1] + F.shape[1]))
        out.append(((a - b) / np.log(2), -.5 * np.log2(1 - r2), r2 / (2 * np.log(2))))
    return np.array(out).mean(0)


def test_entropy_close():
    for f in (H.h60, H.hint):
        bits, gauss, simple = entropy_gap(f)
        assert abs(bits - gauss) < .12 * bits and abs(bits - simple) < .12 * bits, (bits, gauss, simple)


if __name__ == "__main__":
    test_granger_same_errors(), test_cross_spectrum()
    print("exact links ok")
    for f in (H.nothing, H.h60, H.hint):
        print(f.__name__, "bits: logistic, -log2(1-R2)/2, R2/(2 ln 2):", entropy_gap(f).round(4))
    test_entropy_close()
