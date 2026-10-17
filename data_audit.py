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

items = [item for group in scales.values() for item in group]

print("\n1. DATASET STRUCTURE")
print("=" * 65)
print("Observations:", len(df))
print("Variables:", len(df.columns))
print("Duplicate IDs:", df["ID"].duplicated().sum())
print("Missing values:", df.isna().sum().sum())
print("OPENEND exists:", "OPENEND" in df.columns)

print("\n2. VARIABLE NAMES")
print(df.columns.tolist())

print("\n3. INVALID RESPONSE VALUES")
print("=" * 65)
for col in items:
    values = pd.to_numeric(df[col], errors="coerce")
    invalid = (~values.isin([1, 2, 3, 4, 5])).sum()
    if invalid:
        print(col, "invalid values:", invalid)

print("\n4. DEMOGRAPHIC DISTRIBUTIONS")
print("=" * 65)
demographics = [
    "GENDER", "AGEGRP", "EDU", "RESID",
    "OCCUP", "CONTACT", "CONTACTN"
]
for col in demographics:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False).sort_index())

print("\n5. CONSTRUCT DESCRIPTIVE STATISTICS")
print("=" * 65)
for name, columns in scales.items():
    scores = df[columns].apply(
        pd.to_numeric, errors="coerce"
    ).mean(axis=1)
    print(
        f"{name}: N={scores.count()}, "
        f"Mean={scores.mean():.3f}, "
        f"SD={scores.std():.3f}, "
        f"Min={scores.min():.2f}, "
        f"Max={scores.max():.2f}"
    )

print("\n6. STRAIGHT-LINING CHECK")
print("=" * 65)
for name, columns in scales.items():
    uniform = (df[columns].nunique(axis=1) == 1).sum()
    print(f"{name}: {uniform} uniform-response cases")

print("\nAUDIT COMPLETED")
