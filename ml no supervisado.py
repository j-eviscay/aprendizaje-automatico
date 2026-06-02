import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.cluster import AgglomerativeClustering, DBSCAN
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

#PRIMERA PARTE CARGA DE DATOS Y EXPLORARLOS
#definir ruta
ruta = '/home/javier.ev/Escritorio/TRABAJO MACHINE LEARNING/DATASET/lung-cancer.data'

#asginar nombres
nombres_columnas = ['clase']
for i in range(1, 57):
    nombres_columnas.append('atributo_' + str(i))

#cargar datos
df = pd.read_csv(ruta, header=None, names=nombres_columnas, na_values='?')
for col in df.columns:
    moda = df[col].mode()[0]
    df[col] = df[col].fillna(moda)

X = df.drop(columns='clase')
y = df['clase']


#COMPARAR ALGORITMOS DE CLUSTERS
vecinos = NearestNeighbors(n_neighbors=2)
vecinos_ajustados = vecinos.fit(X)
distancias, indices = vecinos_ajustados.kneighbors(X)
distancias = np.sort(distancias, axis=0)
distancias = distancias[:, 1]
plt.figure(figsize=(10, 6))
plt.plot(distancias, color='red')
plt.title('Gráfico de Distancias K-vecinos (Buscando el Epsilon óptimo)')
plt.xlabel('Pacientes ordenados por distancia')
plt.ylabel('Distancia a su vecino más cercano (Epsilon)')
plt.grid(True)
plt.show()

modelo_dbscan = DBSCAN(eps=5, min_samples=2)
grupos_dbscan = modelo_dbscan.fit_predict(X)

if len(set(grupos_dbscan)) > 1:
    silueta_dbscan = silhouette_score(X, grupos_dbscan)
else:
    silueta_dbscan = -1

mejor_silueta_kmeans = -1
mejor_k_kmeans = 0

mejor_silueta_jerarquico = -1
mejor_k_jerarquico = 0

# Probamos a ciegas desde 2 grupos hasta 10 grupos
for k in range(2, 11):
    # Probar K-Means
    grupos_k = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    nota_k = silhouette_score(X, grupos_k)
    if nota_k > mejor_silueta_kmeans:
        mejor_silueta_kmeans = nota_k
        mejor_k_kmeans = k
        
    # Probar Jerárquico
    grupos_j = AgglomerativeClustering(n_clusters=k).fit_predict(X)
    nota_j = silhouette_score(X, grupos_j)
    if nota_j > mejor_silueta_jerarquico:
        mejor_silueta_jerarquico = nota_j
        mejor_k_jerarquico = k

print("\n--- COMPARACION DE LOS 3 ALGORITMOS ---")
print(f"1. K-Means:    Decidió armar {mejor_k_kmeans} grupos. Su nota fue: {mejor_silueta_kmeans:.3f}")
print(f"2. Jerárquico: Decidió armar {mejor_k_jerarquico} grupos. Su nota fue: {mejor_silueta_jerarquico:.3f}")
print(f"3. DBSCAN:     Su nota fue: {silueta_dbscan:.3f}")