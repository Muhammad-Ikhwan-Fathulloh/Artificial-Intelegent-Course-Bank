import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

X, y = load_diabetes(return_X_y=True, as_frame=True)
models = {
    "Linear":           make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge(a=1)":       make_pipeline(StandardScaler(), Ridge(alpha=1)),
    "Lasso(a=0.5)":     make_pipeline(StandardScaler(), Lasso(alpha=0.5)),
    "RandomForest":     RandomForestRegressor(200, random_state=0),
    "GradientBoosting": GradientBoostingRegressor(random_state=0),
}
cv = KFold(5, shuffle=True, random_state=0)
rows = []
for nama, m in models.items():
    r2 = cross_val_score(m, X, y, cv=cv, scoring="r2")
    mae = -cross_val_score(m, X, y, cv=cv, scoring="neg_mean_absolute_error")
    rows.append((nama, r2.mean(), r2.std(), mae.mean()))
print(pd.DataFrame(rows, columns=["model", "R2", "±", "MAE"]).round(3).to_string(index=False))
