import pandas as pd
import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("survey.csv")
items = [f"PJ{i}" for i in range(1, 13)]

X = df[items].astype(float)

# Standardize questionnaire items
X_scaled = StandardScaler().fit_transform(X)

# Maximum-likelihood exploratory factor analysis
fa = FactorAnalysis(
    n_components=1,
    rotation=None,
    random_state=2026
)

fa.fit(X_scaled)

loadings = fa.components_.T[:, 0]

# Orient factor towards positive responses
if loadings.mean() < 0:
    loadings = -loadings

communalities = loadings ** 2
uniqueness = fa.noise_variance_

results = pd.DataFrame({
    "Item": items,
    "Loading": loadings,
    "Communality": communalities,
    "Uniqueness": uniqueness
})

print("\nONE-FACTOR ANALYSIS: PROCEDURAL JUSTICE")
print("=" * 65)
print(results.round(4).to_string(index=False))

print("\nSUMMARY")
print("Mean absolute loading:",
      round(np.abs(loadings).mean(), 4))
print("Minimum absolute loading:",
      round(np.abs(loadings).min(), 4))
print("Maximum absolute loading:",
      round(np.abs(loadings).max(), 4))
print("Mean communality:",
      round(communalities.mean(), 4))

results.to_csv(
    "pj_factor_analysis_fixed.csv",
    index=False
)

print("\nAnalysis completed successfully.")
