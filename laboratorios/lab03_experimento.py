"""Laboratorio 3: mÃ©tricas de mÃ¡scaras sintÃ©ticas, sin dependencias externas de visiÃ³n."""
from pathlib import Path
import numpy as np
import pandas as pd
B=Path(__file__).resolve().parents[1]
y,x=np.ogrid[:100,:100]
real=((x-48)**2+(y-50)**2)<=25**2
filas=[]
for desplazamiento in [0,4,12,24]:
 pred=((x-(48+desplazamiento))**2+(y-50)**2)<=25**2
 inter=np.logical_and(real,pred).sum();union=np.logical_or(real,pred).sum()
 iou=inter/union if union else 1.0
 dice=2*inter/(real.sum()+pred.sum()) if (real.sum()+pred.sum()) else 1.0
 filas.append({'desplazamiento':desplazamiento,'IoU':round(iou,3),'Dice':round(dice,3)})
r=pd.DataFrame(filas);print(r.to_string(index=False));r.to_csv(B/'resultados'/'segmentacion_experimento.csv',index=False)
print('Nota: mIoU requiere promediar IoU por clases; mAP exige detecciones, confianza y reglas de matching, no se sustituye por IoU.')


import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 4, figsize=(10, 5))
for j, d in enumerate([0, 4, 12, 24]):
    pred = ((x-(48+d))**2+(y-50)**2) <= 25**2
    axs[0, j].imshow(real, cmap="gray", vmin=0, vmax=1)
    axs[0, j].set_title("Real")
    axs[1, j].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axs[1, j].set_title(f"Pred. {d} px")
    for ax in axs[:, j]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(B / "resultados" / "mascaras_act3.png", dpi=150)
plt.show()

