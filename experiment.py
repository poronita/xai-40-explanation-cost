"""Error of Monte Carlo Shapley estimates against exact values."""
import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

SEED = 167


def exact_shapley(f, row, base):
    d = len(row)
    masks = np.array(list(itertools.product([0, 1], repeat=d)), dtype=bool)
    values = dict(zip(map(tuple, masks), f(np.where(masks, row, base))))
    phi = np.zeros(d)
    for m, v in values.items():
        k = sum(m)
        for j in range(d):
            if not m[j]:
                w = math.factorial(k) * math.factorial(d - k - 1) / math.factorial(d)
                with_j = m[:j] + (True,) + m[j + 1:]
                phi[j] += w * (values[with_j] - v)
    return phi


def sampled(f, row, base, n, rng):
    phi = np.zeros(len(row))
    for _ in range(n):
        steps = np.tile(base, (len(row) + 1, 1))
        order = rng.permutation(len(row))
        for i, j in enumerate(order, 1):
            steps[i:, j] = row[j]
        phi[order] += np.diff(f(steps))
    return phi / n


def run():
    X, y = load_diabetes(return_X_y=True)
    model = RandomForestRegressor(100, random_state=SEED).fit(X, y)
    row, base = X[3], X.mean(0)
    truth = exact_shapley(model.predict, row, base)
    rng = np.random.default_rng(SEED)
    rows = []
    for n in (5, 20, 80, 200):
        err = [np.abs(sampled(model.predict, row, base, n, rng) - truth).mean() for _ in range(5)]
        rows.append({"orders": n, "model_rows": n * 11, "mean_abs_error": np.mean(err)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(table.orders, table.mean_abs_error, "o-")
    ax.set_xlabel("random orders sampled")
    ax.set_ylabel("error against exact values")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
