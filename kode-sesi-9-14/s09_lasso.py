import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV

X, y = load_diabetes(return_X_y=True, as_frame=True)

lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X, y)
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])).fit(X, y)

print("alpha Lasso terpilih:", round(lasso[-1].alpha_, 3))
print("alpha Ridge terpilih:", ridge[-1].alpha_, "\n")
tab = pd.DataFrame({"Lasso": lasso[-1].coef_, "Ridge": ridge[-1].coef_}, index=X.columns)
print(tab.round(1).to_string())
print("\nFitur dibuang Lasso (koefisien = 0):", list(tab.index[tab.Lasso == 0]))
