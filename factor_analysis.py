import numpy as np
import pandas as pd
from factor_analyzer import (
    FactorAnalyzer,
    calculate_kmo,
    calculate_bartlett_sphericity
)

df = pd.read_csv("survey.csv")

items = [f"PJ{i}" for i in range(1, 13)]
X = df[items].astype(float)

print("\nPROCEDURAL JUSTICE FACTOR ANALYSIS")
print("=" * 65)

# Sampling adequacy
kmo_items, kmo_total = calculate_kmo(X)
chi2, p = calculate_bartlett_sphericity(X)

print(f"KMO overall: {kmo_total:.4f}")
print(f"Bartlett Chi-square: {chi2:.4f}")
print(f"Bartlett p-value: {p:.8g}")

# Eigenvalues
corr = X.corr().values
eigenvalues = np.linalg.eigvalsh(corr)[::-1]

print("\nOBSERVED EIGENVALUES")
for i, value in enumerate(eigenvalues, 1):
    print(f"Factor {i}: {value:.4f}")

# Parallel analysis
rng = np.random.default_rng(2026)
n_iterations = 500
random_eigenvalues = []

for _ in range(n_iterations):
    random_data = np.column_stack([
        rng.permutation(X[col].to_numpy())
        for col in X.columns
    ])
    random_corr = np.corrcoef(random_data, rowvar=False)
    eig = np.linalg.eigvalsh(random_corr)[::-1]
    random_eigenvalues.append(eig)

thresholds = np.percentile(random_eigenvalues, 95, axis=0)

print("\nPARALLEL ANALYSIS")
print("Component | Observed | Random 95th percentile")
for i, (observed, threshold) in enumerate(
    zip(eigenvalues, thresholds), 1
):
    print(f"{i:9d} | {observed:8.4f} | {threshold:8.4f}")

retained = int(np.sum(eigenvalues > thresholds))
print(f"\nSuggested components: {retained}")

# Fit an exploratory one-factor model
fa = FactorAnalyzer(
    n_factors=1,
    rotation=None,
    method="minres"
)
fa.fit(X)

loadings = pd.DataFrame(
    fa.loadings_,
    index=items,
    columns=["Factor_1"]
)

print("\nONE-FACTOR EFA LOADINGS")
print(loadings.round(4).to_string())

print("\nCOMMUNALITIES")
for item, value in zip(items, fa.get_communalities()):
    print(f"{item}: {value:.4f}")

loadings.to_csv("pj_factor_loadings.csv")

print("\nFactor analysis completed.")
