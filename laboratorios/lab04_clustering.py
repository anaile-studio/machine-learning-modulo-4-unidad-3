"""Laboratorio 4: selección de k; métricas externas solo para evaluación."""
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, homogeneity_score, completeness_score
B=Path(__file__).resolve().parents[1]
d=pd.read_csv(B/'datos'/'clientes.csv'); X=d[['frecuencia_normalizada','gasto_normalizado']];ref=d['segmento_referencia']
filas=[]
for k in [2,3,4,5]:
 pred=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(X)
 filas.append({'k':k,'Silhouette':silhouette_score(X,pred),'Homogeneidad':homogeneity_score(ref,pred),'Completitud':completeness_score(ref,pred)})
r=pd.DataFrame(filas).round(3);print(r.to_string(index=False));r.to_csv(B/'resultados'/'clustering_metricas.csv',index=False)
print('Las etiquetas de referencia NO se usaron para entrenar KMeans.')
