from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)

pipe = Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                 ("sc", StandardScaler()), ("reg", Ridge())])
grid = {"poly__degree": [1, 2], "reg__alpha": [0.1, 1, 10, 100, 300]}
gs = GridSearchCV(pipe, grid, cv=5, scoring="r2").fit(Xtr, ytr)

print("parameter terbaik :", gs.best_params_)
print(f"R2 CV (train)     : {gs.best_score_:.3f}")
print(f"R2 pada data test : {r2_score(yte, gs.predict(Xte)):.3f}")
