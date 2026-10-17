import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("survey.csv")

def mean_score(items):
    return df[items].mean(axis=1)

d = pd.DataFrame({
    "ID": df["ID"],
    "PJ": mean_score([f"PJ{i}" for i in range(1,13)]),
    "PE": mean_score([f"PE{i}" for i in range(1,7)]),
    "PC": mean_score([f"PC{i}" for i in range(1,6)]),
    "TP": mean_score([f"TP{i}" for i in range(1,8)]),
    "PC_ref": mean_score(["PC1","PC2","PC3","PC5"]),
    "TP_ref": mean_score(
        ["TP1","TP2","TP3","TP5","TP6","TP7"]
    )
})

def fit_model(data, pc, tp, label):
    x = pd.DataFrame(index=data.index)
    for var in ["PJ", "PE", pc]:
        centered = data[var] - d[var].mean()
        x[var] = centered

    x["PC_squared"] = x[pc] ** 2
    X = sm.add_constant(x)

    model = sm.OLS(data[tp], X).fit(cov_type="HC3")

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)
    print("N:", int(model.nobs))
    print("R2:", round(model.rsquared,4))
    print("Adjusted R2:", round(model.rsquared_adj,4))

    results = pd.DataFrame({
        "B": model.params,
        "SE_HC3": model.bse,
        "p_HC3": model.pvalues,
        "CI_Lower": model.conf_int()[0],
        "CI_Upper": model.conf_int()[1]
    })
    print(results.round(5).to_string())

fit_model(
    d, "PC", "TP",
    "Original scales: quadratic corruption"
)

fit_model(
    d, "PC_ref", "TP_ref",
    "Refined scales: quadratic corruption"
)

# Influence sensitivity: exclude two flagged IDs
# Diagnostic only; not a new primary sample.
sensitivity = d[~d["ID"].isin([157,386])]

fit_model(
    sensitivity, "PC", "TP",
    "Original scales: excluding IDs 157 and 386"
)

print("\nRobustness analysis completed.")
