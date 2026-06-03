from sklearn import naive_bayes
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
import warnings

def calcular_especificidad_vpn_multiclase(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    n_clases = cm.shape[0]
    especificidades = []
    vpns = []
    for i in range(n_clases):
        tp = cm[i, i]
        fn = sum(cm[i, :]) - tp
        fp = sum(cm[:, i]) - tp
        tn = sum(sum(cm)) - tp - fp - fn
        
        especificidad = tn / (tn + fp) if (tn + fp) > 0 else 0
        vpn = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        especificidades.append(especificidad)
        vpns.append(vpn)
    return np.mean(especificidades), np.mean(vpns)

#PRIMERA PARTE SUPERVISADO 10 ATRIBUTOS

#PRIMERA PARTE CARGA DE DATOS Y EXPLORARLOS
#definir ruta
ruta = '/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/DATASET/lung-cancer.data'

#asginar nombres
nombres_columnas = ['clase']
for i in range(1, 57):
    nombres_columnas.append('atributo_' + str(i))

#cargar datos
df = pd.read_csv(ruta, header=None, names=nombres_columnas, na_values='?')

#ver los nulos en el dataset
conteo_nulos = df.isnull().sum()
#mostrar solo las columnas que tengan al menos 1 valor nulo
#print("Columnas con valores nulos:")
#print(conteo_nulos[conteo_nulos > 0])

#reemplazar nulos por la moda
for col in df.columns:
    moda = df[col].mode()[0]
    df[col] = df[col].fillna(moda)


X = df.drop(columns='clase')
y = df['clase']
#hacer print de métricas y print del head
#print(df.describe())
#print(df)

print(df['clase'].value_counts())







#REALIZAR FEATURE SELECTION
variables_seleccionadas_10atributos = SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=42), k=10)
X_seleccionadas_10atributos = variables_seleccionadas_10atributos.fit_transform(X,y)

#rescatar nombres de las columnas
indices_ganadores_10atributos = variables_seleccionadas_10atributos.get_support(indices=True)
nombres_columnas_seleccionadas_10atributos = X.columns[indices_ganadores_10atributos]

#print(f"Los mejores atributos son: {list(nombres_columnas_seleccionadas)}")

#DIVIDIR LOS DATOS EN ENTRENAMIENTO Y PRUEBA
X_entreno_10atributos, X_prueba_10atributos, y_entreno_10atributos, y_prueba_10atributos = train_test_split(X_seleccionadas_10atributos, y, test_size=0.2, random_state=42, stratify=y)

#print(f"Pacientes para Entrenar: {X_entreno_10atributos.shape[0]}")
#print(f"Pacientes para Prueba final: {X_prueba_10atributos.shape[0]}")

#REALIZAR KNN
prueba_knn1 = KNeighborsClassifier(n_neighbors=3)#como el dataset es pequeño le asigno 3 vecinos nomás
prediccion_knn1 = cross_val_predict(prueba_knn1, X_entreno_10atributos, y_entreno_10atributos, cv=10)
matriz_confusion_knn1 = confusion_matrix(y_entreno_10atributos, prediccion_knn1)
print("Matriz de confusion KNN:")
print(matriz_confusion_knn1)

exactitud_knn1 = accuracy_score(y_entreno_10atributos, prediccion_knn1)
precision_knn1 = precision_score(y_entreno_10atributos, prediccion_knn1, average='macro', zero_division=0)
sensibilidad_knn1 = recall_score(y_entreno_10atributos, prediccion_knn1, average='macro', zero_division=0)

print(f"\nExactitud KNN: {exactitud_knn1:.2f}")
print(f"Precisión Promedio KNN: {precision_knn1:.2f}")
print(f"Sensibilidad Promedio KNN: {sensibilidad_knn1:.2f}")

#REALIZAR ARBOL DE DECISIÓN
arbol_decision1 = DecisionTreeClassifier(random_state=42)
prediccion_arbol1 = cross_val_predict(arbol_decision1, X_entreno_10atributos, y_entreno_10atributos, cv=10)
matriz_confusion_arbol1 = confusion_matrix(y_entreno_10atributos, prediccion_arbol1)
print("Matriz de confusion Arbol de Decision:")
print(matriz_confusion_arbol1)

exactitud_arbol1 = accuracy_score(y_entreno_10atributos, prediccion_arbol1)
precision_arbol1 = precision_score(y_entreno_10atributos, prediccion_arbol1, average='macro', zero_division=0)
sensibilidad_arbol1 = recall_score(y_entreno_10atributos, prediccion_arbol1, average='macro', zero_division=0)

print(f"\nExactitud Arbol de Decision: {exactitud_arbol1:.2f}")
print(f"Precisión Promedio Arbol de Decision: {precision_arbol1:.2f}")
print(f"Sensibilidad Promedio Arbol de Decision: {sensibilidad_arbol1:.2f}")

#REALIZAR SVM
prueba_svm1 = SVC(kernel='linear', random_state=42)
prediccion_svm1 = cross_val_predict(prueba_svm1, X_entreno_10atributos, y_entreno_10atributos, cv=10)
matriz_confusion_svm1 = confusion_matrix(y_entreno_10atributos, prediccion_svm1)
print("Matriz de confusion SVM:")
print(matriz_confusion_svm1)

exactitud_svm1 = accuracy_score(y_entreno_10atributos, prediccion_svm1)
precision_svm1 = precision_score(y_entreno_10atributos, prediccion_svm1, average='macro', zero_division=0)
sensibilidad_svm1 = recall_score(y_entreno_10atributos, prediccion_svm1, average='macro', zero_division=0)

print(f"\nExactitud SVM: {exactitud_svm1:.2f}")
print(f"Precisión Promedio SVM: {precision_svm1:.2f}")
print(f"Sensibilidad Promedio SVM: {sensibilidad_svm1:.2f}")

#REALIZAR REGRESION LOGISTICA
prueba_regresion1 = LogisticRegression(random_state=42)
prediccion_regresion1 = cross_val_predict(prueba_regresion1, X_entreno_10atributos, y_entreno_10atributos, cv=10)
matriz_confusion_regresion1 = confusion_matrix(y_entreno_10atributos, prediccion_regresion1)
print("Matriz de confusion Regresion Logistica:")
print(matriz_confusion_regresion1)

exactitud_regresion1 = accuracy_score(y_entreno_10atributos, prediccion_regresion1)
precision_regresion1 = precision_score(y_entreno_10atributos, prediccion_regresion1, average='macro', zero_division=0)
sensibilidad_regresion1 = recall_score(y_entreno_10atributos, prediccion_regresion1, average='macro', zero_division=0)

print(f"\nExactitud Regresion Logistica: {exactitud_regresion1:.2f}")
print(f"Precisión Promedio Regresion Logistica: {precision_regresion1:.2f}")
print(f"Sensibilidad Promedio Regresion Logistica: {sensibilidad_regresion1:.2f}")

#REALIZAR NAIVE BAYES
prueba_naive1 = GaussianNB()
prediccion_naive1 = cross_val_predict(prueba_naive1, X_entreno_10atributos, y_entreno_10atributos, cv=10)
matriz_confusion_naive1 = confusion_matrix(y_entreno_10atributos, prediccion_naive1)
print("Matriz de confusion Naive Bayes:")
print(matriz_confusion_naive1)

exactitud_naive1 = accuracy_score(y_entreno_10atributos, prediccion_naive1)
precision_naive1 = precision_score(y_entreno_10atributos, prediccion_naive1, average='macro', zero_division=0)
sensibilidad_naive1 = recall_score(y_entreno_10atributos, prediccion_naive1, average='macro', zero_division=0)

print(f"\nExactitud Naive Bayes: {exactitud_naive1:.2f}")
print(f"Precisión Promedio Naive Bayes: {precision_naive1:.2f}")
print(f"Sensibilidad Promedio Naive Bayes: {sensibilidad_naive1:.2f}")

# Calcular Especificidad y VPN para la primera parte
esp_knn1, vpn_knn1 = calcular_especificidad_vpn_multiclase(y_entreno_10atributos, prediccion_knn1)
esp_arbol1, vpn_arbol1 = calcular_especificidad_vpn_multiclase(y_entreno_10atributos, prediccion_arbol1)
esp_svm1, vpn_svm1 = calcular_especificidad_vpn_multiclase(y_entreno_10atributos, prediccion_svm1)
esp_regresion1, vpn_regresion1 = calcular_especificidad_vpn_multiclase(y_entreno_10atributos, prediccion_regresion1)
esp_naive1, vpn_naive1 = calcular_especificidad_vpn_multiclase(y_entreno_10atributos, prediccion_naive1)

#GRAFICAR SENSIBILIDAD1
nombres_modelos = ['KNN', 'Arbol de decision', 'SVM', 'Regresion Logistica', 'Naive Bayes']

resultados_sensibilidad = [
    sensibilidad_knn1,
    sensibilidad_arbol1,
    sensibilidad_svm1,
    sensibilidad_regresion1,
    sensibilidad_naive1
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos, resultados_sensibilidad, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Sensibilidad (10 folds) para 10 atributos')
plt.ylabel('Sensibilidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/sensibilidad_10_atributos.png')
plt.show()

#GRAFICAR EXACTITUD1
resultados_exactitud = [
    exactitud_knn1,
    exactitud_arbol1,
    exactitud_svm1,
    exactitud_regresion1,
    exactitud_naive1
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos, resultados_exactitud, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Exactitud (10 folds) para 10 atributos')
plt.ylabel('Exactitud (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/exactitud_10_atributos.png')
plt.show()

#GRAFICAR PRECISION1
resultados_precision = [
    precision_knn1,
    precision_arbol1,
    precision_svm1,
    precision_regresion1,
    precision_naive1
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos, resultados_precision, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Precision (10 folds) para 10 atributos')
plt.ylabel('Precision (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/precision_10_atributos.png')
plt.show()

#GRAFICAR VPN1
resultados_vpn = [
    vpn_knn1,
    vpn_arbol1,
    vpn_svm1,
    vpn_regresion1,
    vpn_naive1
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos, resultados_vpn, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de VPN (10 folds) para 10 atributos')
plt.ylabel('VPN (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/vpn_10_atributos.png')
plt.show()


#GRAFICAR ESPECIFICIDAD1
resultados_especificidad = [
    esp_knn1,
    esp_arbol1,
    esp_svm1,
    esp_regresion1,
    esp_naive1
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos, resultados_especificidad, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Especificidad (10 folds) para 10 atributos')
plt.ylabel('Especificidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/especificidad_10_atributos.png')
plt.show()









#SEGUNDA PARTE SUPERVISADO TODOS LOS ATRIBUTOS
#dividir atributos
X_entreno_todos, X_prueba_todos, y_entreno_todos, y_prueba_todos = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Pacientes para Entrenar: {X_entreno_todos.shape[0]}")
print(f"Pacientes para Prueba final: {X_prueba_todos.shape[0]}")
#REALIZAR KNN
prueba_knn2 = KNeighborsClassifier(n_neighbors=3)#como el dataset es pequeño le asigno 3 vecinos nomás
prediccion_knn2 = cross_val_predict(prueba_knn2, X_entreno_todos, y_entreno_todos, cv=10)
matriz_confusion_knn2 = confusion_matrix(y_entreno_todos, prediccion_knn2)
print("Matriz de confusion KNN:")
print(matriz_confusion_knn2)

exactitud_knn2 = accuracy_score(y_entreno_todos, prediccion_knn2)
precision_knn2 = precision_score(y_entreno_todos, prediccion_knn2, average='macro', zero_division=0)
sensibilidad_knn2 = recall_score(y_entreno_todos, prediccion_knn2, average='macro', zero_division=0)

print(f"\nExactitud KNN: {exactitud_knn2:.2f}")
print(f"Precisión Promedio KNN: {precision_knn2:.2f}")
print(f"Sensibilidad Promedio KNN: {sensibilidad_knn2:.2f}")

#REALIZAR ARBOL DE DECISION
arbol_decision2 = DecisionTreeClassifier(random_state=42)
prediccion_arbol2 = cross_val_predict(arbol_decision2, X_entreno_todos, y_entreno_todos, cv=10)
matriz_confusion_arbol2 = confusion_matrix(y_entreno_todos, prediccion_arbol2)
print("Matriz de confusion Arbol de Decision:")
print(matriz_confusion_arbol2)

exactitud_arbol2 = accuracy_score(y_entreno_todos, prediccion_arbol2)
precision_arbol2 = precision_score(y_entreno_todos, prediccion_arbol2, average='macro', zero_division=0)
sensibilidad_arbol2 = recall_score(y_entreno_todos, prediccion_arbol2, average='macro', zero_division=0)

print(f"\nExactitud Arbol de Decision: {exactitud_arbol2:.2f}")
print(f"Precisión Promedio Arbol de Decision: {precision_arbol2:.2f}")
print(f"Sensibilidad Promedio Arbol de Decision: {sensibilidad_arbol2:.2f}")

#REALIZAR NAIVE
prueba_naive2 = GaussianNB()
prediccion_naive2 = cross_val_predict(prueba_naive2, X_entreno_todos, y_entreno_todos, cv=10)
matriz_confusion_naive2 = confusion_matrix(y_entreno_todos, prediccion_naive2)
print("Matriz de confusion Naive Bayes:")
print(matriz_confusion_naive2)

exactitud_naive2 = accuracy_score(y_entreno_todos, prediccion_naive2)
precision_naive2 = precision_score(y_entreno_todos, prediccion_naive2, average='macro', zero_division=0)
sensibilidad_naive2 = recall_score(y_entreno_todos, prediccion_naive2, average='macro', zero_division=0)

print(f"\nExactitud Naive Bayes: {exactitud_naive2:.2f}")
print(f"Precisión Promedio Naive Bayes: {precision_naive2:.2f}")
print(f"Sensibilidad Promedio Naive Bayes: {sensibilidad_naive2:.2f}")

#REALIZAR SVM
prueba_svm2 = SVC(kernel='linear', random_state=42)
prediccion_svm2 = cross_val_predict(prueba_svm2, X_entreno_todos, y_entreno_todos, cv=10)
matriz_confusion_svm2 = confusion_matrix(y_entreno_todos, prediccion_svm2)
print("Matriz de confusion SVM:")
print(matriz_confusion_svm2)

exactitud_svm2 = accuracy_score(y_entreno_todos, prediccion_svm2)
precision_svm2 = precision_score(y_entreno_todos, prediccion_svm2, average='macro', zero_division=0)
sensibilidad_svm2 = recall_score(y_entreno_todos, prediccion_svm2, average='macro', zero_division=0)

print(f"\nExactitud SVM: {exactitud_svm2:.2f}")
print(f"Precisión Promedio SVM: {precision_svm2:.2f}")
print(f"Sensibilidad Promedio SVM: {sensibilidad_svm2:.2f}")

#REALIZAR REGRESION LOGISTICA
prueba_regresion2 = LogisticRegression(random_state=42, max_iter=1000)
prediccion_regresion2 = cross_val_predict(prueba_regresion2, X_entreno_todos, y_entreno_todos, cv=10)
matriz_confusion_regresion2 = confusion_matrix(y_entreno_todos, prediccion_regresion2)
print("Matriz de confusion Regresion Logistica:")
print(matriz_confusion_regresion2)

exactitud_regresion2 = accuracy_score(y_entreno_todos, prediccion_regresion2)
precision_regresion2 = precision_score(y_entreno_todos, prediccion_regresion2, average='macro', zero_division=0)
sensibilidad_regresion2 = recall_score(y_entreno_todos, prediccion_regresion2, average='macro', zero_division=0)

print(f"\nExactitud Regresion Logistica: {exactitud_regresion2:.2f}")
print(f"Precisión Promedio Regresion Logistica: {precision_regresion2:.2f}")
print(f"Sensibilidad Promedio Regresion Logistica: {sensibilidad_regresion2:.2f}")

# Calcular Especificidad y VPN para la segunda parte
esp_knn2, vpn_knn2 = calcular_especificidad_vpn_multiclase(y_entreno_todos, prediccion_knn2)
esp_arbol2, vpn_arbol2 = calcular_especificidad_vpn_multiclase(y_entreno_todos, prediccion_arbol2)
esp_naive2, vpn_naive2 = calcular_especificidad_vpn_multiclase(y_entreno_todos, prediccion_naive2)
esp_svm2, vpn_svm2 = calcular_especificidad_vpn_multiclase(y_entreno_todos, prediccion_svm2)
esp_regresion2, vpn_regresion2 = calcular_especificidad_vpn_multiclase(y_entreno_todos, prediccion_regresion2)

#GRAFICAR SENSIBILIDAD2
nombres_modelos2 = ['KNN', 'Arbol de decision', 'SVM', 'Regresion Logistica', 'Naive Bayes']

resultados_sensibilidad = [
    sensibilidad_knn2,
    sensibilidad_arbol2,
    sensibilidad_svm2,
    sensibilidad_regresion2,
    sensibilidad_naive2
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos2, resultados_sensibilidad, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Sensibilidad (10 folds) para todos los atributos')
plt.ylabel('Sensibilidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/sensibilidad_todos_atributos.png')
plt.show()

#GRAFICAR EXACTITUD2
resultados_exactitud = [
    exactitud_knn2,
    exactitud_arbol2,
    exactitud_svm2,
    exactitud_regresion2,
    exactitud_naive2
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos2, resultados_exactitud, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Exactitud (10 folds) para todos los atributos')
plt.ylabel('Exactitud (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/exactitud_todos_atributos.png')
plt.show()  

#GRAFICAR PRECISION2
resultados_precision = [
    precision_knn2,
    precision_arbol2,
    precision_svm2,
    precision_regresion2,
    precision_naive2
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos2, resultados_precision, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Precision (10 folds) para todos los atributos')
plt.ylabel('Precision (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/precision_todos_atributos.png')
plt.show()  

#GRAFICAR VPN2
resultados_vpn = [
    vpn_knn2,
    vpn_arbol2,
    vpn_svm2,
    vpn_regresion2,
    vpn_naive2
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos2, resultados_vpn, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de VPN (10 folds) para todos los atributos')
plt.ylabel('VPN (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/vpn_todos_atributos.png')
plt.show()

#GRAFICAR ESPECIFICIDAD2
resultados_especificidad = [
    esp_knn2,
    esp_arbol2,
    esp_svm2,
    esp_regresion2,
    esp_naive2
]
plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos2, resultados_especificidad, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Especificidad (10 folds) para todos los atributos')
plt.ylabel('Especificidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/especificidad_todos_atributos.png')
plt.show()








#TERCERA PARTE SUPERVISADO CON FEATURE SELECTION INTELIGENTE
#REALIZAR FEATURE SELECTION INTELIGENTE
selector_inteligente = SelectFromModel(RandomForestClassifier(random_state=42))
X_seleccionadas_inteligente = selector_inteligente.fit_transform(X,y)
indices_rf = selector_inteligente.get_support(indices=True)
atributos_seleccionados_inteligente = X.columns[indices_rf]

print("\n--- SELECCIÓN AUTOMÁTICA CON RANDOM FOREST ---")
print(f"El algoritmo decidió quedarse solo con {len(atributos_seleccionados_inteligente)} atributos óptimos.")
print(f"Los atributos elegidos son: {list(atributos_seleccionados_inteligente)}")

X_entreno_fi, X_prueba_fi, y_entreno_fi, y_prueba_fi = train_test_split(X_seleccionadas_inteligente, y, test_size=0.2, random_state=42, stratify=y)
#print(f"Pacientes para Entrenar: {X_entreno_fi.shape[0]}")
#print(f"Pacientes para Prueba final: {X_prueba_fi.shape[0]}")

#REALIZAR KNN
prueba_knn3 = KNeighborsClassifier(n_neighbors=3)
prediccion_knn3 = cross_val_predict(prueba_knn3, X_entreno_fi, y_entreno_fi, cv=10)
matriz_confusion_knn3 = confusion_matrix(y_entreno_fi, prediccion_knn3)
print("Matriz de confusion KNN:")
print(matriz_confusion_knn3)

exactitud_knn3 = accuracy_score(y_entreno_fi, prediccion_knn3)
precision_knn3 = precision_score(y_entreno_fi, prediccion_knn3, average='macro', zero_division=0)
sensibilidad_knn3 = recall_score(y_entreno_fi, prediccion_knn3, average='macro', zero_division=0)

print(f"\nExactitud KNN: {exactitud_knn3:.2f}")
print(f"Precisión Promedio KNN: {precision_knn3:.2f}")
print(f"Sensibilidad Promedio KNN: {sensibilidad_knn3:.2f}")

#REALIZAR ARBOL DE DECISION
arbol_decision3 = DecisionTreeClassifier(random_state=42)
prediccion_arbol3 = cross_val_predict(arbol_decision3, X_entreno_fi, y_entreno_fi, cv=10)
matriz_confusion_arbol3 = confusion_matrix(y_entreno_fi, prediccion_arbol3)
print("Matriz de confusion Arbol de Decision:")
print(matriz_confusion_arbol3)

exactitud_arbol3 = accuracy_score(y_entreno_fi, prediccion_arbol3)
precision_arbol3 = precision_score(y_entreno_fi, prediccion_arbol3, average='macro', zero_division=0)
sensibilidad_arbol3 = recall_score(y_entreno_fi, prediccion_arbol3, average='macro', zero_division=0)

print(f"\nExactitud Arbol de Decision: {exactitud_arbol3:.2f}")
print(f"Precisión Promedio Arbol de Decision: {precision_arbol3:.2f}")
print(f"Sensibilidad Promedio Arbol de Decision: {sensibilidad_arbol3:.2f}")

#REALIZAR NAIVE
prueba_naive3 = GaussianNB()
prediccion_naive3 = cross_val_predict(prueba_naive3, X_entreno_fi, y_entreno_fi, cv=10)
matriz_confusion_naive3 = confusion_matrix(y_entreno_fi, prediccion_naive3)
print("Matriz de confusion Naive Bayes:")
print(matriz_confusion_naive3)

exactitud_naive3 = accuracy_score(y_entreno_fi, prediccion_naive3)
precision_naive3 = precision_score(y_entreno_fi, prediccion_naive3, average='macro', zero_division=0)
sensibilidad_naive3 = recall_score(y_entreno_fi, prediccion_naive3, average='macro', zero_division=0)

print(f"\nExactitud Naive Bayes: {exactitud_naive3:.2f}")
print(f"Precisión Promedio Naive Bayes: {precision_naive3:.2f}")
print(f"Sensibilidad Promedio Naive Bayes: {sensibilidad_naive3:.2f}")

#REALIZAR SVM
prueba_svm3 = SVC(kernel='linear', random_state=42)
prediccion_svm3 = cross_val_predict(prueba_svm3, X_entreno_fi, y_entreno_fi, cv=10)
matriz_confusion_svm3 = confusion_matrix(y_entreno_fi, prediccion_svm3)
print("Matriz de confusion SVM:")
print(matriz_confusion_svm3)

exactitud_svm3 = accuracy_score(y_entreno_fi, prediccion_svm3)
precision_svm3 = precision_score(y_entreno_fi, prediccion_svm3, average='macro', zero_division=0)
sensibilidad_svm3 = recall_score(y_entreno_fi, prediccion_svm3, average='macro', zero_division=0)

print(f"\nExactitud SVM: {exactitud_svm3:.2f}")
print(f"Precisión Promedio SVM: {precision_svm3:.2f}")
print(f"Sensibilidad Promedio SVM: {sensibilidad_svm3:.2f}")

#REALIZAR REGRESION LOGISTICA
prueba_regresion3 = LogisticRegression(random_state=42, max_iter=1000)
prediccion_regresion3 = cross_val_predict(prueba_regresion3, X_entreno_fi, y_entreno_fi, cv=10)
matriz_confusion_regresion3 = confusion_matrix(y_entreno_fi, prediccion_regresion3)
print("Matriz de confusion Regresion Logistica:")
print(matriz_confusion_regresion3)

exactitud_regresion3 = accuracy_score(y_entreno_fi, prediccion_regresion3)
precision_regresion3 = precision_score(y_entreno_fi, prediccion_regresion3, average='macro', zero_division=0)
sensibilidad_regresion3 = recall_score(y_entreno_fi, prediccion_regresion3, average='macro', zero_division=0)

print(f"\nExactitud Regresion Logistica: {exactitud_regresion3:.2f}")
print(f"Precisión Promedio Regresion Logistica: {precision_regresion3:.2f}")
print(f"Sensibilidad Promedio Regresion Logistica: {sensibilidad_regresion3:.2f}")

# Calcular Especificidad y VPN para la tercera parte
esp_knn3, vpn_knn3 = calcular_especificidad_vpn_multiclase(y_entreno_fi, prediccion_knn3)
esp_arbol3, vpn_arbol3 = calcular_especificidad_vpn_multiclase(y_entreno_fi, prediccion_arbol3)
esp_naive3, vpn_naive3 = calcular_especificidad_vpn_multiclase(y_entreno_fi, prediccion_naive3)
esp_svm3, vpn_svm3 = calcular_especificidad_vpn_multiclase(y_entreno_fi, prediccion_svm3)
esp_regresion3, vpn_regresion3 = calcular_especificidad_vpn_multiclase(y_entreno_fi, prediccion_regresion3)


#GRAFICAR SENSIBILIDAD3
nombres_modelos6 = ['KNN', 'Arbol de decision', 'SVM', 'Regresion Logistica', 'Naive Bayes']

resultados_sensibilidad6 = [
    sensibilidad_knn3,
    sensibilidad_arbol3,
    sensibilidad_svm3,
    sensibilidad_regresion3,
    sensibilidad_naive3
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos6, resultados_sensibilidad6, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Sensibilidad (10 folds) para feature selection inteligente')
plt.ylabel('Sensibilidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/sensibilidad_seleccion_inteligente.png')
plt.show()

#GRAFICAR EXACTITUD3
resultados_exactitud3 = [
    exactitud_knn3,
    exactitud_arbol3,
    exactitud_svm3,
    exactitud_regresion3,
    exactitud_naive3
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos6, resultados_exactitud3, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Exactitud (10 folds) para feature selection inteligente')
plt.ylabel('Exactitud (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/exactitud_seleccion_inteligente.png')
plt.show()  

#GRAFICAR PRECISION3
resultados_precision3 = [
    precision_knn3,
    precision_arbol3,
    precision_svm3,
    precision_regresion3,
    precision_naive3
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos6, resultados_precision3, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Precisión (10 folds) para feature selection inteligente')
plt.ylabel('Precisión (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/precision_seleccion_inteligente.png')
plt.show()  

#GRAFICAR VPN3
resultados_vpn3 = [
    vpn_knn3,
    vpn_arbol3,
    vpn_svm3,
    vpn_regresion3,
    vpn_naive3
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos6, resultados_vpn3, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de VPN (10 folds) para feature selection inteligente')
plt.ylabel('VPN (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/vpn_seleccion_inteligente.png')
plt.show()  

#GRAFICAR ESPECIFICIDAD3
resultados_especificidad3 = [
    esp_knn3,
    esp_arbol3,
    esp_svm3,
    esp_regresion3,
    esp_naive3
]

plt.figure(figsize=(10, 6))
plt.bar(nombres_modelos6, resultados_especificidad3, color=['blue', 'green', 'orange', 'purple', 'red'])
plt.title('Comparativa de Especificidad (10 folds) para feature selection inteligente')
plt.ylabel('Especificidad (0 a 1)')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--')
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/especificidad_seleccion_inteligente.png')
plt.show()  










#GRAFICAR MEJOR MODELO DE CADA CATEGORIA DE LOS 3 TESTEOS
tabla = pd.DataFrame({
    'Modelo': ['KNN1', 'Arbol de decision1', 'SVM1', 'Regresion Logistica1', 'Naive Bayes1', 'KNN2', 'Arbol de decision2', 'SVM2', 'Regresion Logistica2', 'Naive Bayes2', 'KNN3', 'Arbol de decision3', 'SVM3', 'Regresion Logistica3', 'Naive Bayes3'],
    'Exactitud': [exactitud_knn1, exactitud_arbol1, exactitud_svm1, exactitud_regresion1, exactitud_naive1, exactitud_knn2, exactitud_arbol2, exactitud_svm2, exactitud_regresion2, exactitud_naive2, exactitud_knn3, exactitud_arbol3, exactitud_svm3, exactitud_regresion3, exactitud_naive3],
    'Precision': [precision_knn1, precision_arbol1, precision_svm1, precision_regresion1, precision_naive1, precision_knn2, precision_arbol2, precision_svm2, precision_regresion2, precision_naive2, precision_knn3, precision_arbol3, precision_svm3, precision_regresion3, precision_naive3],
    'Sensibilidad': [sensibilidad_knn1, sensibilidad_arbol1, sensibilidad_svm1, sensibilidad_regresion1, sensibilidad_naive1, sensibilidad_knn2, sensibilidad_arbol2, sensibilidad_svm2, sensibilidad_regresion2, sensibilidad_naive2, sensibilidad_knn3, sensibilidad_arbol3, sensibilidad_svm3, sensibilidad_regresion3, sensibilidad_naive3]
})
print(tabla)

#MÉTRICAS ADICIONALES Y CURVA ROC

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# Imprimir Tabla Extendida
tabla_extendida = pd.DataFrame({
    'Modelo': [
        'KNN1', 'Arbol de decision1', 'SVM1', 'Regresion Logistica1', 'Naive Bayes1',
        'KNN2', 'Arbol de decision2', 'SVM2', 'Regresion Logistica2', 'Naive Bayes2',
        'KNN3', 'Arbol de decision3', 'SVM3', 'Regresion Logistica3', 'Naive Bayes3'
    ],
    'Exactitud': [
        exactitud_knn1, exactitud_arbol1, exactitud_svm1, exactitud_regresion1, exactitud_naive1,
        exactitud_knn2, exactitud_arbol2, exactitud_svm2, exactitud_regresion2, exactitud_naive2,
        exactitud_knn3, exactitud_arbol3, exactitud_svm3, exactitud_regresion3, exactitud_naive3
    ],
    'Precision (VPP)': [
        precision_knn1, precision_arbol1, precision_svm1, precision_regresion1, precision_naive1,
        precision_knn2, precision_arbol2, precision_svm2, precision_regresion2, precision_naive2,
        precision_knn3, precision_arbol3, precision_svm3, precision_regresion3, precision_naive3
    ],
    'Sensibilidad': [
        sensibilidad_knn1, sensibilidad_arbol1, sensibilidad_svm1, sensibilidad_regresion1, sensibilidad_naive1,
        sensibilidad_knn2, sensibilidad_arbol2, sensibilidad_svm2, sensibilidad_regresion2, sensibilidad_naive2,
        sensibilidad_knn3, sensibilidad_arbol3, sensibilidad_svm3, sensibilidad_regresion3, sensibilidad_naive3
    ],
    'Especificidad': [
        esp_knn1, esp_arbol1, esp_svm1, esp_regresion1, esp_naive1,
        esp_knn2, esp_arbol2, esp_svm2, esp_regresion2, esp_naive2,
        esp_knn3, esp_arbol3, esp_svm3, esp_regresion3, esp_naive3
    ],
    'VPN': [
        vpn_knn1, vpn_arbol1, vpn_svm1, vpn_regresion1, vpn_naive1,
        vpn_knn2, vpn_arbol2, vpn_svm2, vpn_regresion2, vpn_naive2,
        vpn_knn3, vpn_arbol3, vpn_svm3, vpn_regresion3, vpn_naive3
    ]
})

print("\n--- TABLA COMPARATIVA CON TODAS LAS MÉTRICAS (INCLUYENDO ESPECIFICIDAD Y VPN) ---")
print(tabla_extendida.to_string(index=False))

# GRAFICAR CURVAS ROC PARA MODELOS CON FEATURE SELECTION INTELIGENTE (PARTE 3)
plt.figure(figsize=(10, 6))

modelos_roc = {
    'KNN': (prueba_knn3, X_entreno_fi),
    'Arbol de decision': (arbol_decision3, X_entreno_fi),
    'SVM': (prueba_svm3, X_entreno_fi),
    'Regresion Logistica': (prueba_regresion3, X_entreno_fi),
    'Naive Bayes': (prueba_naive3, X_entreno_fi)
}

classes = np.unique(y_entreno_fi)
y_bin = label_binarize(y_entreno_fi, classes=classes)

for nombre, (modelo, X_data) in modelos_roc.items():
    # Obtener probabilidades o función de decisión para ROC
    if hasattr(modelo, "predict_proba"):
        probabilidades = cross_val_predict(modelo, X_data, y_entreno_fi, cv=10, method='predict_proba')
    else:
        probabilidades = cross_val_predict(modelo, X_data, y_entreno_fi, cv=10, method='decision_function')
    
    fpr = dict()
    tpr = dict()
    for i in range(len(classes)):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probabilidades[:, i])
        
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(classes))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(classes)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(classes)
    
    roc_auc = auc(all_fpr, mean_tpr)
    plt.plot(all_fpr, mean_tpr, label=f'{nombre} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Tasa de Falsos Positivos (FPR)')
plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
plt.title('Curva ROC Macro-Average (10-fold CV) - Selección Inteligente')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig('/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/INFORME/curva_roc_seleccion_inteligente.png')
plt.show()