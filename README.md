# SIAE-ML 2.0 | Módulo 4 - Unidad 3

**Material didáctico propuesto, no repositorio ni dataset oficial de INACAP.**
Unidad: Métricas y Optimización de modelos de Machine Learning. 6 clases de 180 minutos.

## Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python generar_datos.py
```

## Ejecución (desde la carpeta raíz)

```bash
python laboratorios/lab01_regresion.py
python laboratorios/lab02_clasificacion.py
python laboratorios/lab03_segmentacion.py
python laboratorios/lab04_clustering.py
python laboratorios/lab05_anomalias.py
python laboratorios/lab06_integracion.py
```

Los CSV se generan en `datos/`. Los resultados tabulares se guardan en `resultados/`.
Las etiquetas de referencia de clustering/anomalías no son variables de entrenamiento.

## Clases y vínculo con diapositivas
1. Regresión (diapositivas 1-4): Lab 01 y Actividad 1.
2. Clasificación binaria/multiclase (diapositivas 5-7): Lab 02.
3. Segmentación visual y primer análisis clustering (diapositivas 8-10): Lab 03; inicio Lab 04.
4. Clustering y anomalías (ampliación requerida por evaluación): Lab 04 y Lab 05.
5. Optimización, validación cruzada e integración: Lab 06.
6. Presentación, defensa, bibliografía y cierre (diapositivas 11-12): evidencias finales.

## Alcance y evaluación
La actividad sumativa oficial requiere un caso y base de datos **entregados por el docente**. Esta carpeta contiene datos sintéticos para practicar: NO reemplazan automáticamente ese caso. No se debe confundir evaluación con datos de entrenamiento. El Lab 05 es una demostración de tasas en datos etiquetados y no demuestra generalización.

## Publicación como repositorio Git
`git init`, `git add .`, `git commit -m "Material U3 SIAE-ML"` y publicar en GitHub con el método habitual. No se ha publicado remotamente ni se ha creado un repositorio en la cuenta del docente.
