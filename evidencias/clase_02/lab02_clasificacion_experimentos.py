"""Laboratorio 2: clasificación binaria y multiclase (diapositivas 5-7)."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
B=Path(__file__).resolve().parents[1]
for archivo,objetivo in [('pedidos.csv','retraso'),('incidencias.csv','tipo_incidencia')]:
 d=pd.read_csv(B/'datos'/archivo); X=d.drop(columns=objetivo);y=d[objetivo]
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
 modelo=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
 pred=modelo.predict(Xte)
 print('\n',archivo,'\n',classification_report(yte,pred,zero_division=0))
 print('Matriz de confusión:\n',confusion_matrix(yte,pred))
 if archivo=='pedidos.csv':
  score=modelo.predict_proba(Xte)[:,1]
  print('AUC:',round(roc_auc_score(yte,score),3))
  for umbral in [.3,.5,.7]:
   p=(score>=umbral).astype(int)
   tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
   print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
   print("Especificidad:", round(tn / (tn + fp), 3))
   print("Costo simulado:", 10000 * fp + 80000 * fn)
   print('Umbral:',umbral,'Precisión:',round(precision_score(yte,p,zero_division=0),3),'Recall:',round(recall_score(yte,p,zero_division=0),3),'F1:',round(f1_score(yte,p,zero_division=0),3))

