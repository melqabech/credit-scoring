"""Discrétisation supervisée, Weight of Evidence (WoE) et Information Value (IV).

Convention : WoE = ln(%bons / %mauvais). Une WoE élevée = segment peu risqué.
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def _bin_index(x, edges):
    return np.searchsorted(edges[1:-1], x, side="right")


class WoEBinner:
    def __init__(self, max_bins=6, min_bin_frac=0.05, monotonic=True, nominal=(), smoothing=0.5, seed=42):
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self.monotonic = monotonic
        self.nominal = set(nominal)
        self.smoothing = smoothing
        self.seed = seed

    # ---------- construction des bornes ----------
    def _initial_edges(self, x, y):
        uniq = np.unique(x)
        if len(uniq) <= 2 * self.max_bins:
            inner = (uniq[:-1] + uniq[1:]) / 2
        else:
            tree = DecisionTreeClassifier(max_leaf_nodes=self.max_bins,
                                          min_samples_leaf=self.min_bin_frac, random_state=self.seed)
            tree.fit(x.reshape(-1, 1), y)
            thr = tree.tree_.threshold[tree.tree_.feature >= 0]
            inner = np.sort(np.unique(thr))
        return np.concatenate([[-np.inf], inner, [np.inf]])

    @staticmethod
    def _stats(x, y, edges):
        idx = _bin_index(x, edges)
        nb = len(edges) - 1
        n = np.bincount(idx, minlength=nb)
        bad = np.bincount(idx, weights=y, minlength=nb)
        return n, bad

    def _merge_small(self, x, y, edges):
        min_n = self.min_bin_frac * len(x)
        while len(edges) > 2:
            n, _ = self._stats(x, y, edges)
            i = int(np.argmin(n))
            if n[i] >= min_n:
                break
            if i == 0:
                j = 1
            elif i == len(n) - 1:
                j = i - 1
            else:
                j = i - 1 if n[i - 1] <= n[i + 1] else i + 1
            edges = np.delete(edges, max(i, j))  # supprime la borne entre i et j
        return edges

    def _merge_monotone(self, x, y, edges):
        direction = np.sign(np.corrcoef(x, y)[0, 1]) or 1.0
        while len(edges) > 2:
            n, bad = self._stats(x, y, edges)
            rate = bad / np.maximum(n, 1)
            diffs = np.diff(rate) * direction
            viol = np.where(diffs < 0)[0]
            if len(viol) == 0:
                break
            k = viol[0]
            edges = np.delete(edges, k + 1)
        return edges

    # ---------- API ----------
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        self.edges_, self.woe_, self.tables_ = {}, {}, {}
        G, B = (y == 0).sum(), (y == 1).sum()
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            edges = self._initial_edges(x, y)
            edges = self._merge_small(x, y, edges)
            if self.monotonic and col not in self.nominal:
                edges = self._merge_monotone(x, y, edges)
            n, bad = self._stats(x, y, edges)
            good = n - bad
            pg = (good + self.smoothing) / (G + self.smoothing * len(n))
            pb = (bad + self.smoothing) / (B + self.smoothing * len(n))
            woe = np.log(pg / pb)
            iv = (pg - pb) * woe
            self.edges_[col] = edges
            self.woe_[col] = woe
            self.tables_[col] = pd.DataFrame({
                "variable": col, "bin": [self._label(edges, i) for i in range(len(n))],
                "n": n.astype(int), "share": n / len(x), "bad": bad.astype(int),
                "bad_rate": bad / np.maximum(n, 1), "woe": woe, "iv": iv,
            })
        self.iv_ = pd.Series({c: t["iv"].sum() for c, t in self.tables_.items()}).sort_values(ascending=False)
        return self

    @staticmethod
    def _label(edges, i):
        lo, hi = edges[i], edges[i + 1]
        f = lambda v: f"{v:,.4g}"
        if np.isinf(lo):
            return f"< {f(hi)}"
        if np.isinf(hi):
            return f">= {f(lo)}"
        return f"[{f(lo)} ; {f(hi)}["

    def bin_index(self, X):
        return pd.DataFrame({c: _bin_index(X[c].to_numpy(dtype=float), self.edges_[c])
                             for c in X.columns if c in self.edges_},
                            index=X.index)

    def transform(self, X, cols=None):
        cols = cols or [c for c in X.columns if c in self.edges_]
        return pd.DataFrame({c: self.woe_[c][_bin_index(X[c].to_numpy(dtype=float), self.edges_[c])]
                             for c in cols}, index=X.index)

    def table(self, cols=None):
        cols = cols or list(self.tables_)
        return pd.concat([self.tables_[c] for c in cols], ignore_index=True)

    def stability(self, X_other, y_other, cols=None):
        """Compare les bins appris sur train avec un autre échantillon :
        PSI de la répartition par bin et conservation de l'ordre des taux de défaut."""
        cols = cols or list(self.tables_)
        y_other = np.asarray(y_other, dtype=float)
        rows = []
        for c in cols:
            t = self.tables_[c]
            idx = _bin_index(X_other[c].to_numpy(dtype=float), self.edges_[c])
            nb = len(t)
            n = np.bincount(idx, minlength=nb)
            bad = np.bincount(idx, weights=y_other, minlength=nb)
            share_o = np.maximum(n / n.sum(), 1e-6)
            share_t = np.maximum(t["share"].to_numpy(), 1e-6)
            psi = float(((share_o - share_t) * np.log(share_o / share_t)).sum())
            rate_o = bad / np.maximum(n, 1)
            if nb > 2:
                rank_corr = pd.Series(t["bad_rate"].to_numpy()).corr(pd.Series(rate_o), method="spearman")
            else:
                rank_corr = 1.0 if np.sign(np.diff(t["bad_rate"]))[0] == np.sign(np.diff(rate_o))[0] else -1.0
            rows.append({"variable": c, "n_bins": nb, "psi_bins": psi, "rank_corr_bad_rate": rank_corr,
                         "max_abs_bad_rate_gap": float(np.max(np.abs(rate_o - t["bad_rate"].to_numpy())))})
        return pd.DataFrame(rows)
