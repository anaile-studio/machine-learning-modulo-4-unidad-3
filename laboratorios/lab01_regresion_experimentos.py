"""Laboratorio 1: regresión, evaluación con MAE, MSE, RMSE, MAPE, R2."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
B=Path(__file__).resolve().parents[1]; d=pd.read_csv(B/'datos'/'ventas.csv')
X=d.drop(columns='ventas_unidades'); y=d['ventas_unidades']
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
filas=[]
for nombre,modelo in [('LinearRegression',LinearRegression()),('Ridge(alpha=1000)',Ridge(alpha=1000))]:
    modelo.fit(Xtr,ytr); pred=modelo.predict(Xte)
    filas.append({'modelo':nombre,'MAE':mean_absolute_error(yte,pred),'MSE':mean_squared_error(yte,pred),'RMSE':np.sqrt(mean_squared_error(yte,pred)),'MAPE_pct':100*mean_absolute_percentage_error(yte,pred),'R2':r2_score(yte,pred)})
resultado=pd.DataFrame(filas).round(3); print(resultado.to_string(index=False))
resultado.to_csv(B/'evidencias'/'clase_01'/'experimento_C_alpha_1000.csv',index=False)




