import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import linear_reset

df = pd.read_csv("survey.csv")

data = pd.DataFrame({
    "PJ": df[[f"PJ{i}" for i in range(1,13)]].mean(axis=1),
    "PE": df[[f"PE{i}" for i in range(1,7)]].mean(axis=1),
    "PC": df[[f"PC{i}" for i in range(1,6)]].mean(axis=1),
    "TP": df[[f"TP{i}" for i in range(1,8)]].mean(axis=1)
})

X = sm.add_constant(data[["PJ","PE","PC"]])
y = data["TP"]

model = sm.OLS(y, X).fit()
influence = model.get_influence()

studentized = influence.resid_studentized_external
cooks = influence.cooks_distance[0]
leverage = influence.hat_matrix_diag

n = len(data)
p = X.shape[1]

print("\nREGRESSION INFLUENCE DIAGNOSTICS")
print("=" * 60)

print("N:", n)
print("Parameters including intercept:", p)

print("\nSTUDENTIZED RESIDUALS")
print("Minimum:", round(studentized.min(),4))
print("Maximum:", round(studentized.max(),4))
print("Cases |residual| > 3:",
      int(np.sum(np.abs(studentized)>3)))

print("\nCOOK'S DISTANCE")
print("Maximum:", round(cooks.max(),4))
print("Threshold 4/n:", round(4/n,4))
print("Cases above threshold:",
      int(np.sum(cooks>4/n)))
print("Cases above 1:",
      int(np.sum(cooks>1)))

print("\nLEVERAGE")
print("Maximum:", round(leverage.max(),4))
print("Threshold 2p/n:", round(2*p/n,4))
print("Cases above threshold:",
      int(np.sum(leverage>2*p/n)))

print("\nRAMSEY RESET TEST")
try:
    reset = linear_reset(
        model, power=2, use_f=True
    )
    print("F statistic:", round(float(reset.fvalue),4))
    print("p-value:", round(float(reset.pvalue),6))
except Exception as e:
    print("RESET test error:", e)

diagnostics = pd.DataFrame({
    "ID": df["ID"],
    "Studentized_Residual": studentized,
    "Cooks_Distance": cooks,
    "Leverage": leverage
})

diagnostics.to_csv(
    "regression_diagnostics.csv",
    index=False
)

print("\nTOP 10 INFLUENTIAL CASES")
print(
    diagnostics.sort_values(
        "Cooks_Distance", ascending=False
    ).head(10).round(4).to_string(index=False)
)

print("\nDiagnostics completed.")
