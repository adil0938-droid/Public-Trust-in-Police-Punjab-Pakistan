import pandas as pd
import numpy as np
from itertools import combinations

df = pd.read_csv("survey.csv")

scales = {
    "PJ": [f"PJ{i}" for i in range(1, 13)],
    "PE": [f"PE{i}" for i in range(1, 7)],
    "PC": [f"PC{i}" for i in range(1, 6)],
    "TP": [f"TP{i}" for i in range(1, 8)]
}

def htmt(items_a, items_b):
    cols = items_a + items_b
    corr = df[cols].corr().abs()

    cross = corr.loc[items_a, items_b].to_numpy().mean()

    def within(items):
        values = [
            corr.loc[i, j]
            for i, j in combinations(items, 2)
        ]
        return np.mean(values)

    denominator = np.sqrt(
        within(items_a) * within(items_b)
    )
    return cross / denominator

names = list(scales)
matrix = pd.DataFrame(
    np.eye(len(names)),
    index=names,
    columns=names
)

for a, b in combinations(names, 2):
    value = htmt(scales[a], scales[b])
    matrix.loc[a, b] = value
    matrix.loc[b, a] = value

print("\nHTMT DISCRIMINANT VALIDITY MATRIX")
print("=" * 60)
print(matrix.round(4).to_string())

print("\nPAIRS REQUIRING ATTENTION (HTMT >= 0.85)")
found = False

for a, b in combinations(names, 2):
    value = matrix.loc[a, b]
    if value >= 0.85:
        print(f"{a} - {b}: {value:.4f}")
        found = True

if not found:
    print("No pairs exceed 0.85.")

print("\nCORRUPTION AND TRUST ITEM CORRELATIONS")
pc = scales["PC"]
tp = scales["TP"]

item_corr = df[pc + tp].corr().loc[pc, tp]
print(item_corr.round(3).to_string())

print("\nREFINED SCALE SENSITIVITY")
pc_ref = ["PC1", "PC2", "PC3", "PC5"]
tp_ref = ["TP1", "TP2", "TP3",
          "TP5", "TP6", "TP7"]

print(
    "Original PC-TP HTMT:",
    round(htmt(pc, tp), 4)
)
print(
    "Refined PC-TP HTMT:",
    round(htmt(pc_ref, tp_ref), 4)
)

matrix.to_csv("htmt_matrix.csv")
item_corr.to_csv("pc_tp_item_correlations.csv")

print("\nAnalysis completed.")
