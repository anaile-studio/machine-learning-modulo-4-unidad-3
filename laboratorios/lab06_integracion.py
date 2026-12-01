"""Laboratorio 6: validación cruzada y comparación de hiperparámetros."""
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.metrics import classification_report,roc_auc_score
B=Path(__file__).resolve().parents[1]
d=pd.read_csv(B/'datos'/'pedidos.csv');X=d.drop(columns='retraso');y=d['retraso']
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
pipe=Pipeline([('escalado',StandardScaler()),('modelo',LogisticRegression(max_iter=1000))])
cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=42)
search=GridSearchCV(pipe,{'modelo__C':[.1,1,10],'modelo__class_weight':[None,'balanced']},scoring='f1',cv=cv,n_jobs=1)
search.fit(Xtr,ytr)
pred=search.predict(Xte);prob=search.predict_proba(Xte)[:,1]
print('Mejores parámetros:',search.best_params_,'F1 CV:',round(search.best_score_,3))
print('Resultados TEST (única evaluación final):\n',classification_report(yte,pred,zero_division=0))
print('ROC-AUC TEST:',round(roc_auc_score(yte,prob),3))
(B/'resultados'/'integracion_resumen.txt').write_text('Mejores parámetros: '+str(search.best_params_)+'\nF1 CV: '+str(round(search.best_score_,3))+'\nAUC TEST: '+str(round(roc_auc_score(yte,prob),3))+'\n',encoding='utf8')
