# Quantum Feature Surrogates: estrategias de muestreo en mantenimiento predictivo

Repositorio del estudio presentado para el IEEE Computer Society PUCP. El proyecto compara estrategias de selección de datos en una variante híbrida inspirada en Quantum Feature Surrogates (QFS), usando el conjunto AI4I 2020.

## Estado del estudio

La versión actual del artículo está en paper/paper_ieee_results_updated.tex. La carpeta también contiene su bibliografía IEEE y la figura de resultados. El análisis reporta diez semillas de validación cruzada estratificada de cinco pliegues sobre un subconjunto fijo de 2000 registros (339 fallos; prevalencia enriquecida de 16.95%). Compara muestreo aleatorio, estratificado, representativo y activo, además de las referencias Classical-Raw, QFS-Aug completo y Random Forest completo.

El protocolo calcula las características cuánticas para todas las instancias del pliegue antes del muestreo. Por ello, reducir el tamaño de la muestra reduce los datos usados para ajustar el clasificador, pero no el número de evaluaciones cuánticas.

## Archivos

- paper/: fuente LaTeX, referencias y gráfica usada por el artículo.
- scripts/run_qfs_multiseed.py: experimento reproducible de diez semillas y pruebas pareadas.
- results/multiseed/: resultados detallados, resumen por estrategia y pruebas estadísticas.
- notebooks/qfs_sampling_experiment.ipynb: notebook de una versión exploratoria inicial.
- results/results_summary.csv y results/fig1_performance.png: resultados de esa versión exploratoria inicial; no son los resultados actuales del artículo.

## Reproducir el análisis actual

Se requiere Python y las dependencias listadas en requirements.txt.

~~~bash
pip install -r requirements.txt
python scripts/run_qfs_multiseed.py --seeds 10 --output results/multiseed
~~~

El script genera tablas CSV de métricas y comparaciones estadísticas. Para compilar el artículo, abre paper/paper_ieee_results_updated.tex con una distribución LaTeX que incluya IEEEtran y BibTeX; la figura y references.bib se encuentran en la misma carpeta.

## Datos

El experimento utiliza AI4I 2020 Predictive Maintenance Dataset, disponible en https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset, DOI: 10.24432/C5HS5C. El subconjunto experimental se construyó con los 339 fallos del dataset y 1661 registros normales seleccionados con semilla 2026; por tanto, sus métricas no estiman directamente el desempeño a la prevalencia original de 3.39%.

## Autora

Keisy Meily Barzola Jacobin - Pontificia Universidad Católica del Perú.
