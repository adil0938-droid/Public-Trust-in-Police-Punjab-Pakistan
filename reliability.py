import pandas as pd
import numpy as np

df = pd.read_csv("survey.csv")

scales = {
    "Procedural Justice": [f"PJ{i}" for i in range(1, 13)],
    "Police Effectiveness": [f"PE{i}" for i in range(1, 7)],
    "Perceived Corruption": [f"PC{i}" for i in range(1, 6)],
    "Public Trust": [f"TP{i}" for i in range(1, 8)],
    "Police Legitimacy": [f"PL{i}" for i in range(1, 5)]
}

def alpha(x):
    x = x.dropna()
    k = x.shape[1]
    item_var = x.var(ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    if k < 2 or total_var == 0:
        return np.nan
    return k / (k - 1) * (1 - item_var / total_var)

summary = []
details = []

for name, items in scales.items():
    x = df[items].apply(pd.to_numeric).dropna()

    a = alpha(x)
    summary.append({
        "Construct": name,
        "N": len(x),
        "Items": len(items),
        "Alpha": round(a, 4)
    })

    for item in items:
        remaining = x.drop(columns=item)
        r = x[item].corr(remaining.sum(axis=1))

        details.append({
            "Construct": name,
            "Item": item,
            "Item_Total_r": round(r, 4),
            "Alpha_Deleted": round(alpha(remaining), 4)
        })

summary = pd.DataFrame(summary)
details = pd.DataFrame(details)

print("\nCRONBACH ALPHA SUMMARY")
print(summary.to_string(index=False))

print("\nITEM-LEVEL RELIABILITY")
print(details.to_string(index=False))

print("\nALTERNATIVE SCALE SPECIFICATIONS")

alternatives = {
    "Corruption without PC4":
        [f"PC{i}" for i in [1, 2, 3, 5]],
    "Trust without TP4":
        [f"TP{i}" for i in [1, 2, 3, 5, 6, 7]],
    "Legitimacy without PL3":
        ["PL1", "PL2", "PL4"]
}

for name, items in alternatives.items():
    print(f"{name}: alpha = {alpha(df[items]):.4f}")

summary.to_csv("reliability_summary.csv", index=False)
details.to_csv("reliability_items.csv", index=False)

print("\nResults saved successfully.")
