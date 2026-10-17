import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("survey.csv")

df["PJ"] = df[[f"PJ{i}" for i in range(1,13)]].mean(axis=1)
df["PE"] = df[[f"PE{i}" for i in range(1,7)]].mean(axis=1)
df["PC"] = df[[f"PC{i}" for i in range(1,6)]].mean(axis=1)
df["TP"] = df[[f"TP{i}" for i in range(1,8)]].mean(axis=1)

df["PC_c"] = df["PC"] - df["PC"].mean()
df["PC_sq"] = df["PC_c"] ** 2

controls = (
    "C(GENDER) + C(AGEGRP) + C(EDU) + "
    "C(RESID) + C(OCCUP) + C(CONTACT)"
)

models = {
    "Model 1 - Original":
        "TP ~ PJ + PE + PC_c",
    "Model 2 - Demographic adjusted":
        "TP ~ PJ + PE + PC_c + " + controls,
    "Model 3 - Nonlinear adjusted":
        "TP ~ PJ + PE + PC_c + PC_sq + " + controls
}

for name, formula in models.items():
    model = smf.ols(formula, data=df).fit(cov_type="HC3")

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("N:", int(model.nobs))
    print("R-squared:", round(model.rsquared, 4))
    print("Adjusted R-squared:", round(model.rsquared_adj, 4))

    print("\nMAIN PREDICTORS")
    for term in ["PJ", "PE", "PC_c", "PC_sq"]:
        if term in model.params.index:
            ci = model.conf_int().loc[term]
            print(
                f"{term}: B={model.params[term]:.4f}, "
                f"SE={model.bse[term]:.4f}, "
                f"p={model.pvalues[term]:.6g}, "
                f"95% CI=[{ci.iloc[0]:.4f}, {ci.iloc[1]:.4f}]"
            )

    print("\nFULL COEFFICIENTS")
    print(model.summary().tables[1])

print("\nDEMOGRAPHIC REGRESSION COMPLETED")
