import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan

df = pd.read_csv("survey.csv")

def score(items):
    return df[items].mean(axis=1)

data = pd.DataFrame({
    "PJ": score([f"PJ{i}" for i in range(1, 13)]),
    "PE": score([f"PE{i}" for i in range(1, 7)]),
    "PC": score([f"PC{i}" for i in range(1, 6)]),
    "TP": score([f"TP{i}" for i in range(1, 8)]),
    "PC_refined": score(["PC1","PC2","PC3","PC5"]),
    "TP_refined": score(
        ["TP1","TP2","TP3","TP5","TP6","TP7"]
    )
})

def run_model(predictors, outcome, label):
    x = data[predictors]
    y = data[outcome]
    X = sm.add_constant(x)

    model = sm.OLS(y, X).fit()
    robust = model.get_robustcov_results(cov_type="HC3")

    # Standardized regression coefficients
    z_x = (x - x.mean()) / x.std(ddof=1)
    z_y = (y - y.mean()) / y.std(ddof=1)
    z_X = sm.add_constant(z_x)
    standardized = sm.OLS(z_y, z_X).fit()

    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)
    print(model.summary())

    print("\nHC3 ROBUST REGRESSION RESULTS")
    print(robust.summary())

    print("\nSTANDARDIZED BETA COEFFICIENTS")
    print(standardized.params.round(4))

    print("\nVARIANCE INFLATION FACTORS")
    vif = pd.DataFrame({
        "Variable": predictors,
        "VIF": [
            variance_inflation_factor(X.values, i + 1)
            for i in range(len(predictors))
        ]
    })
    print(vif.round(4).to_string(index=False))

    print("\nMODEL FIT")
    print("N:", int(model.nobs))
    print("R-squared:", round(model.rsquared, 4))
    print("Adjusted R-squared:", round(model.rsquared_adj, 4))
    print("F statistic:", round(model.fvalue, 4))
    print("F p-value:", model.f_pvalue)

    bp = het_breuschpagan(model.resid, X)
    print("\nBREUSCH-PAGAN TEST")
    print("LM statistic:", round(bp[0], 4))
    print("LM p-value:", round(bp[1], 6))

    results = pd.DataFrame({
        "Variable": model.params.index,
        "B": model.params.values,
        "SE_HC3": robust.bse,
        "p_HC3": robust.pvalues,
        "CI_Lower_HC3": robust.conf_int()[:, 0],
        "CI_Upper_HC3": robust.conf_int()[:, 1]
    })
    results["Beta"] = [
        np.nan if name == "const"
        else standardized.params[name]
        for name in results["Variable"]
    ]

    filename = label.lower().replace(" ", "_") + ".csv"
    results.to_csv(filename, index=False)

run_model(
    ["PJ", "PE", "PC"],
    "TP",
    "Original Model"
)

run_model(
    ["PJ", "PE", "PC_refined"],
    "TP_refined",
    "Refined Model"
)

print("\nREGRESSION ANALYSIS COMPLETED")
