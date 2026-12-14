# Quantum Feature Surrogates: Impact of Sampling Strategies in Industrial Machine Learning

Repositorio oficial del proyecto **"El efecto de las estrategias de muestreo en los Quantum Feature Surrogates aplicados al Machine Learning industrial"** (IEEE Computer Society PUCP Student Branch Chapter - Quantum Technical Community).

## Descripción del Proyecto
Este proyecto implementa y evalúa un pipeline híbrido cuántico-clásico basado en **Quantum Feature Surrogates (QFS)**. Se utiliza un circuito cuántico parametrizado de 5 qubits para extraer características (*feature map*) de forma *off-line*, y posteriormente se entrena un modelo sustituto clásico (*Ridge Classifier*) comparando tres estrategias de muestreo:
- **Muestreo Aleatorio** (línea base)
- **Muestreo Representativo** (K-Means / cobertura geométrica)
- **Muestreo Activo** (selección por incertidumbre)

## Base de Datos Utilizada
- **Nombre:** AI4I 2020 Predictive Maintenance Dataset
- **Fuente:** UCI Machine Learning Repository (ID: 601) — [Enlace oficial](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Licencia:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Descripción:** Conjunto de datos sintético que refleja mantenimiento predictivo industrial real. Contiene 10,000 instancias y 5 variables numéricas de sensores (*Air temperature*, *Process temperature*, *Rotational speed*, *Torque*, *Tool wear*) junto con la etiqueta binaria de fallo de máquina (*Machine failure*). En el experimento se utiliza un subconjunto estratificado de 2,000 instancias.

## Estructura del Repositorio
```text
├── notebooks/
│   └── qfs_sampling_experiment.ipynb   # Notebook de Google Colab con el experimento completo
├── results/
│   ├── results_summary.csv             # Métricas (5-fold CV) para cada estrategia y tamaño
│   └── fig1_performance.png            # Gráfica comparativa de F1-Score y ROC-AUC
├── requirements.txt                    # Dependencias de Python
└── README.md                           # Documentación del proyecto
```

## Cómo Reproducir los Resultados
1. Clona este repositorio o abre `notebooks/qfs_sampling_experiment.ipynb` en Google Colab.
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecuta todas las celdas del notebook. El script descargará automáticamente el dataset desde UCI, extraerá las características cuánticas con PennyLane y generará `results_summary.csv` y `fig1_performance.png`.

## Autora
- **Keisy Meily Barzola Jacobin** — Estudios Generales Ciencias, Pontificia Universidad Católica del Perú (PUCP).
