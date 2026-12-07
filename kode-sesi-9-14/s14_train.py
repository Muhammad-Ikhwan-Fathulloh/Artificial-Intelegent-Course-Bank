import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

model = RandomForestClassifier(200, random_state=0).fit(Xtr, ytr)
print("akurasi uji: %.3f" % model.score(Xte, yte))

joblib.dump(model, "model.joblib")                  # simpan model untuk API
print("model disimpan → model.joblib")
