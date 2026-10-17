import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("survey.csv")

constructs = {
    "Police Effectiveness": [f"PE{i}" for i in range(1, 7)],
    "Perceived Corruption": [f"PC{i}" for i in range(1, 6)],
    "Public Trust": [f"TP{i}" for i in range(1, 8)]
}

all_results = []

for name, items in constructs.items():
    X = df[items].astype(float)
    Z = StandardScaler().fit_transform(X)

    # Correlation matrix eigenvalues
    corr = np.corrcoef(Z, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(corr)[::-1]

    # Permutation-based parallel analysis
    rng = np.random.default_rng(2026)
    random_eigenvalues = []

    for _ in range(500):
        random_X = np.column_stack([
            rng.permutation(Z[:, j])
            for j in range(Z.shape[1])
        ])
        random_corr = np.corrcoef(
            random_X, rowvar=False
        )
        random_eigenvalues.append(
            np.linalg.eigvalsh(random_corr)[::-1]
        )

    thresholds = np.percentile(
        random_eigenvalues, 95, axis=0
    )
    retained = int(
        np.sum(eigenvalues > thresholds)
    )

    # Maximum-likelihood one-factor model
    fa = FactorAnalysis(
        n_components=1,
        random_state=2026
    )
    fa.fit(Z)

    loadings = fa.components_.T[:, 0]

    if loadings.mean() < 0:
        loadings = -loadings

    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    print("Eigenvalues:",
          np.round(eigenvalues, 4))
    print("Parallel analysis components:", retained)

    for item, loading in zip(items, loadings):
        print(
            f"{item}: loading={loading:.4f}, "
            f"communality={loading**2:.4f}"
        )

        all_results.append({
            "Construct": name,
            "Item": item,
            "Loading": loading,
            "Communality": loading**2
        })

    print("Mean loading:",
          round(np.mean(loadings), 4))

pd.DataFrame(all_results).to_csv(
    "remaining_factor_loadings.csv",
    index=False
)

print("\nFactor analysis completed.")
