import pandas as pd

# datasets
from sklearn.datasets import load_iris
from ucimlrepo import fetch_ucirepo

# divisão de dados
from sklearn.model_selection import train_test_split

# modelos
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# seleção de atributos
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

# métricas
from sklearn.metrics import accuracy_score, mean_squared_error


#classificação, Iris
iris = load_iris()

X_iris = iris.data
y_iris = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

modelo = RandomForestClassifier()

modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

acc_normal = accuracy_score(y_test, y_pred)

print("Acurácia IRIS (sem seleção):", acc_normal)

selector = SelectKBest(score_func=f_classif, k=2)

X_new = selector.fit_transform(X_iris, y_iris)

print("Atributos selecionados IRIS:", selector.get_support())

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_new, y_iris, test_size=0.3, random_state=42
)

modelo2 = RandomForestClassifier()

modelo2.fit(X_train2, y_train2)

y_pred2 = modelo2.predict(X_test2)

acc_selected = accuracy_score(y_test2, y_pred2)

print("Acurácia IRIS (com seleção):", acc_selected)


#regressão, Wine Quality
wine = fetch_ucirepo(id=186)

X_wine = wine.data.features
y_wine = wine.data.targets["quality"]

X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_wine, y_wine, test_size=0.3, random_state=42
)

modelo_w = RandomForestRegressor()

modelo_w.fit(X_train_w, y_train_w)

y_pred_w = modelo_w.predict(X_test_w)

mse_normal = mean_squared_error(y_test_w, y_pred_w)

print("Erro WINE (sem seleção):", mse_normal)

selector_w = SelectKBest(score_func=f_regression, k=5)

X_new_w = selector_w.fit_transform(X_wine, y_wine)

print("Atributos selecionados WINE:", selector_w.get_support())

X_train_w2, X_test_w2, y_train_w2, y_test_w2 = train_test_split(
    X_new_w, y_wine, test_size=0.3, random_state=42
)

modelo_w2 = RandomForestRegressor()

modelo_w2.fit(X_train_w2, y_train_w2)

y_pred_w2 = modelo_w2.predict(X_test_w2)

mse_selected = mean_squared_error(y_test_w2, y_pred_w2)

print("Erro WINE (com seleção):", mse_selected)


#final
print("\n=== COMPARAÇÃO FINAL ===")

print("\nIRIS:")
print("Sem seleção:", acc_normal)
print("Com seleção:", acc_selected)

print("\nWINE:")
print("Sem seleção:", mse_normal)
print("Com seleção:", mse_selected)