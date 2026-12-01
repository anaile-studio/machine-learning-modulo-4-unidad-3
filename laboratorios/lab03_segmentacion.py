"""Laboratorio 3: métricas de máscaras sintéticas, sin dependencias externas de visión."""
from pathlib import Path
import numpy as np
import pandas as pd
B=Path(__file__).resolve().parents[1]
y,x=np.ogrid[:100,:100]
real=((x-48)**2+(y-50)**2)<=25**2
filas=[]
for desplazamiento in [0,8,20,48]:
 pred=((x-(48+desplazamiento))**2+(y-50)**2)<=25**2
 inter=np.logical_and(real,pred).sum();union=np.logical_or(real,pred).sum()
 iou=inter/union if union else 1.0
 dice=2*inter/(real.sum()+pred.sum()) if (real.sum()+pred.sum()) else 1.0
 filas.append({'desplazamiento':desplazamiento,'IoU':round(iou,3),'Dice':round(dice,3)})
r=pd.DataFrame(filas);print(r.to_string(index=False));r.to_csv(B/'resultados'/'segmentacion_metricas.csv',index=False)
print('Nota: mIoU requiere promediar IoU por clases; mAP exige detecciones, confianza y reglas de matching, no se sustituye por IoU.')
