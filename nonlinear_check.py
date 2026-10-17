import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import linear_reset

df = pd.read_csv("survey.csv")

d = pd.DataFrame({
    "PJ": df[[f"PJ{i}" for i in range(1,13)]].mean(axis=1),
    "PE": df[[f"PE{i}" for i in range(1,7)]].mean(axis=1),
    "PC": df[[f"PC{i}" for i in range(1,6)]].mean(axis=1),
    "TP": df[[f"TP{i}" for i in range(1,8)]].mean(axis=1)
})

# Center predictors before creating squared terms
for v in ["PJ", "PE", "PC"]:
    d[v + "_c"] = d[v] - d[v].mean()
    d[v + "_sq"] = d[v + "_c"] ** 2

y = d["TP"]

linear_terms = ["PJ_c", "PE_c", "PC_c"]
quadratic_terms = linear_terms + [
    "PJ_sq", "PE_sq", "PC_sq"
]

m1 = sm.OLS(
    y, sm.add_constant(d[linear_terms])
).fit()

m2 = sm.OLS(
    y, sm.add_constant(d[quadratic_terms])
).fit()

print("\nMODEL COMPARISON")
print("=" * 65)
print("Linear R2:", round(m1.rsquared, 4))
print("Quadratic R2:", round(m2.rsquared, 4))
print("Linear adjusted R2:",
      round(m1.rsquared_adj, 4))
print("Quadratic adjusted R2:",
      round(m2.rsquared_adj, 4))

print("\nNESTED MODEL COMPARISON")
print(anova_lm(m1, m2).round(5).to_string())

print("\nQUADRATIC MODEL — HC3 ROBUST")
robust = m2.get_robustcov_results(cov_type="HC3")
print(robust.summary())

print("\nRESET TEST AFTER QUADRATIC TERMS")
reset = linear_reset(m2, power=2, use_f=True)
print("F:", round(float(reset.fvalue), 4))
print("p:", round(float(reset.pvalue), 6))

print("\nINDIVIDUAL SQUARED TERMS")
names = m2.model.exog_names
for term in ["PJ_sq", "PE_sq", "PC_sq"]:
    i = names.index(term)
    print(
        term,
        "B =", round(robust.params[i], 4),
        "p =", round(robust.pvalues[i], 6)
    )

print("\nAnalysis completed.")
