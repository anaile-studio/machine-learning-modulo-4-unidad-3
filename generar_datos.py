"""Datos sintéticos para SIAE-ML U3, NO son datos oficiales de la sumativa."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_classification

BASE = Path(__file__).resolve().parent / 'datos'
BASE.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
# Regresión: ventas semanales de una tienda
n=240
publicidad=rng.uniform(100,3000,n)
visitas=rng.integers(200,2400,n)
precio=rng.uniform(14,40,n)
ventas=120+0.13*publicidad+0.45*visitas-8*precio+rng.normal(0,110,n)
pd.DataFrame({'publicidad_clp_miles':publicidad.round(1),'visitas':visitas,'precio_miles':precio.round(2),'ventas_unidades':np.maximum(20,ventas).round(0)}).to_csv(BASE/'ventas.csv',index=False)
# Clasificación binaria: retrasos de pedidos
X,y=make_classification(n_samples=400,n_features=5,n_informative=3,n_redundant=0,weights=[0.83,0.17],flip_y=0.02,random_state=42)
pd.DataFrame(X,columns=['distancia','carga','demanda','trafico','clima']).assign(retraso=y).to_csv(BASE/'pedidos.csv',index=False)
# Multiclase: incidencias
X,y=make_classification(n_samples=330,n_features=5,n_informative=4,n_redundant=0,n_classes=3,n_clusters_per_class=1,random_state=42)
pd.DataFrame(X,columns=['senal_1','senal_2','senal_3','senal_4','senal_5']).assign(tipo_incidencia=y).to_csv(BASE/'incidencias.csv',index=False)
# Clustering con etiquetas de referencia que NO se utilizan al entrenar
X,y=make_blobs(n_samples=300,centers=[[-3,-2],[1,3],[5,-1]],cluster_std=[1.0,1.25,0.85],random_state=42)
pd.DataFrame({'frecuencia_normalizada':X[:,0],'gasto_normalizado':X[:,1],'segmento_referencia':y}).to_csv(BASE/'clientes.csv',index=False)
# Anomalías: etiqueta 1 = anomalía real de referencia
normales=rng.normal(0,1,(270,3)); anomalias=rng.normal(5,1.25,(30,3))
X=np.vstack([normales,anomalias]); labels=np.r_[np.zeros(270,dtype=int),np.ones(30,dtype=int)]
ix=rng.permutation(len(X))
pd.DataFrame(X[ix],columns=['importe_relativo','frecuencia_relativa','horario_relativo']).assign(anomalia_real=labels[ix]).to_csv(BASE/'operaciones.csv',index=False)
print('Se generaron 5 datasets sintéticos en',BASE)
