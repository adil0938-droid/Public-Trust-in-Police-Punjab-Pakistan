import pandas as pd
import numpy as np

df = pd.read_csv("survey.csv")

dimensions = {
    "Respect": ["PJ1", "PJ2", "PJ3"],
    "Neutrality": ["PJ4", "PJ5", "PJ6"],
    "Voice": ["PJ7", "PJ8", "PJ9"],
    "Fairness": ["PJ10", "PJ11", "PJ12"]
}

def alpha(data):
    k = data.shape[1]
    total_variance = data.sum(axis=1).var(ddof=1)
    if total_variance <= 0:
        return np.nan
    return (k / (k - 1)) * (
        1 - data.var(ddof=1).sum() / total_variance
    )

scores = pd.DataFrame(index=df.index)
results = []

for name, items in dimensions.items():
    data = df[items]
    scores[name] = data.mean(axis=1)

    results.append({
        "Dimension": name,
        "Items": len(items),
        "Mean": round(scores[name].mean(), 4),
        "SD": round(scores[name].std(), 4),
        "Alpha": round(alpha(data), 4)
    })

print("\nPROCEDURAL JUSTICE DIMENSION RELIABILITY")
print(pd.DataFrame(results).to_string(index=False))

print("\nCORRELATIONS BETWEEN DIMENSIONS")
print(scores.corr().round(4).to_string())

print("\nALL 12 PROCEDURAL JUSTICE ITEMS")
print("Cronbach Alpha:", round(alpha(
    df[[f"PJ{i}" for i in range(1, 13)]]
), 4))

scores.to_csv("pj_dimension_scores.csv", index=False)

print("\nAnalysis completed.")
