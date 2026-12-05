# Prueba_Tecnica_DS

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Desarrollo de una prueba técnica, donde se implementarán todos los conocimientos en Ciencia de Datos & GitHub.

## Organización del Proyecto

```
├── LICENSE            <- Licencia de código abierto (si se elige una)
├── Makefile           <- Archivo Makefile con comandos útiles como `make data` o `make train`
├── README.md          <- Archivo README principal para los desarrolladores que usen este proyecto.
├── data
│   ├── external       <- Datos provenientes de fuentes de terceros.
│   ├── interim        <- Datos intermedios que han sido transformados.
│   ├── processed      <- Conjuntos de datos finales y canónicos listos para el modelado.
│   └── raw            <- Volcado de datos originales e inmutables.
│
├── docs               <- Proyecto mkdocs predeterminado; ver www.mkdocs.org para más detalles
│
├── models             <- Modelos entrenados y serializados, predicciones o resúmenes de modelos
│
├── notebooks          <- Jupyter notebooks. La convención de nombres es un número (para ordenar),
│                         las iniciales del creador y una breve descripción separada por `-`, ej.
│                         `1.0-jqp-exploracion-inicial-datos`.
│
├── pyproject.toml     <- Archivo de configuración del proyecto con metadatos del paquete para 
│                         prueba_tecnica_ds y configuración para herramientas como black
│
├── references         <- Diccionarios de datos, manuales y cualquier otro material explicativo.
│
├── reports            <- Análisis generados en formato HTML, PDF, LaTeX, etc.
│   └── figures        <- Gráficos y figuras generados para ser utilizados en los reportes
│
├── requirements.txt   <- Archivo de dependencias para reproducir el entorno de análisis, ej.
│                         generado con `pip freeze > requirements.txt`
│
├── setup.cfg          <- Archivo de configuración para flake8
│
└── prueba_tecnica_ds   <- Código fuente para uso en este proyecto.
    │
    ├── __init__.py             <- Convierte a prueba_tecnica_ds en un módulo de Python
    │
    ├── config.py               <- Almacena variables útiles y configuraciones
    │
    ├── dataset.py              <- Scripts para descargar o generar datos
    │
    ├── features.py             <- Código para crear características (features) para el modelado
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Código para ejecutar inferencias con modelos entrenados          
    │   └── train.py            <- Código para entrenar modelos
    │
    └── plots.py                <- Código para crear visualizaciones
```
