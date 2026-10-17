import pandas as pd
from scipy import stats

df = pd.read_csv("survey.csv")

scales = {
    "PJ": [f"PJ{i}" for i in range(1, 13)],
    "PE": [f"PE{i}" for i in range(1, 7)],
    "PC": [f"PC{i}" for i in range(1, 6)],
    "TP": [f"TP{i}" for i in range(1, 8)]
}

scores = pd.DataFrame(index=df.index)

for name, items in scales.items():
    scores[name] = df[items].mean(axis=1)

print("\n1. DESCRIPTIVE STATISTICS")
print(scores.describe().round(4).to_string())

print("\n2. COVARIANCE MATRIX")
print(scores.cov().round(4).to_string())

print("\n3. PEARSON CORRELATION MATRIX")
print(scores.corr().round(4).to_string())

print("\n4. CORRELATIONS WITH PUBLIC TRUST")
for name in ["PJ", "PE", "PC"]:
    r, p = stats.pearsonr(scores[name], scores["TP"])
    print(f"{name} vs TP: r={r:.4f}, p={p:.6g}")

print("\n5. CONCEPTUALLY REFINED SCALES")

scores["PC_refined"] = df[
    ["PC1", "PC2", "PC3", "PC5"]
].mean(axis=1)

scores["TP_refined"] = df[
    ["TP1", "TP2", "TP3", "TP5", "TP6", "TP7"]
].mean(axis=1)

for name in ["PJ", "PE", "PC_refined"]:
    r, p = stats.pearsonr(
        scores[name], scores["TP_refined"]
    )
    print(
        f"{name} vs TP_refined: "
        f"r={r:.4f}, p={p:.6g}"
    )

scores.to_csv("construct_scores.csv", index=False)
scores.cov().to_csv("covariance_matrix.csv")
scores[["PJ","PE","PC","TP"]].corr().to_csv(
    "correlation_matrix.csv"
)

print("\nResults saved successfully.")
