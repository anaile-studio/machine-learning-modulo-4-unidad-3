"""Laboratorio 5: detección y tasa de falsos positivos con etiquetas solo de evaluación."""
from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
B=Path(__file__).resolve().parents[1]
d=pd.read_csv(B/'datos'/'operaciones.csv'); X=d.drop(columns='anomalia_real');y=d['anomalia_real']
filas=[]
for c in [.05,.10,.15]:
 model=IsolationForest(contamination=c,random_state=42).fit(X)
 pred=(model.predict(X)==-1).astype(int)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 filas.append({'contamination':c,'TP':tp,'FP':fp,'FN':fn,'TN':tn,'tasa_deteccion':tp/(tp+fn) if tp+fn else 0,'tasa_falsos_positivos':fp/(fp+tn) if fp+tn else 0})
r=pd.DataFrame(filas).round(3);print(r.to_string(index=False));r.to_csv(B/'resultados'/'anomalias_metricas.csv',index=False)
print('Experimento didáctico: evaluación sobre el mismo conjunto para ilustrar métricas; NO estima generalización a datos nuevos.')
