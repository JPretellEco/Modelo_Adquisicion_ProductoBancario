## Descripción del Cambio

<!-- Resume qué problema resuelve este PR y qué cambios técnicos se implementaron. -->

**Issue relacionado:** Closes #<!-- número_del_issue -->

## Tipo de Entrega

- [ ] `[DATA]` Ingesta, limpieza o validación de esquemas
- [ ] `[EDA]` Análisis exploratorio y diagnóstico estadístico
- [ ] `[FEAT]` Ingeniería de características o pipelines de transformación
- [ ] `[MODEL]` Entrenamiento, validación cruzada o ajuste de hiperparámetros
- [ ] `[EVAL]` Evaluación de métricas, calibración o interpretabilidad
- [ ] `[FIX]` Corrección de errores o bugs en código/datos
- [ ] `[CHORE/DOCS]` Configuración, refactorización o documentación

## Checklist de Calidad (Data Science & Git)

### Reproducibilidad y Arquitectura
- [ ] Las rutas de archivos utilizan `prueba_tecnica_ds/config.py` (`pathlib`) sin rutas absolutas locales (`C:/Users/...`).
- [ ] Se fijaron semillas aleatorias (`random_state`) en particiones, muestreo y modelos.
- [ ] Si se instalaron nuevas librerías, se actualizó `requirements.txt`.

### Rigor Metodológico
- [ ] **Sin Data Leakage:** Imputadores, escaladores y codificadores se ajustan (`fit`) exclusivamente sobre el conjunto de entrenamiento.
- [ ] La lógica reutilizable está modularizada en `prueba_tecnica_ds/` y no duplicada en múltiples notebooks.

### Higiene del Repositorio
- [ ] No se subieron datasets pesados (`data/raw/`, `data/processed/`) ni modelos binarios grandes fuera de `.gitignore`.
- [ ] Los Jupyter Notebooks incluidos tienen las salidas limpias (*Clear All Outputs*) o son exclusivamente reportes finales acordados.
- [ ] El código cumple con el formato y linting configurado (`ruff check .` / `black`).

## Resultados y Evidencia Técnica

| Métrica / Indicador | Baseline / Anterior | Propuesta Actual |
| :--- | :--- | :--- |
| Shape del dataset | - | - |
| Métrica principal (ej. ROC-AUC / F1) | - | - |

## Cómo Probar esta Rama (Instrucciones para el Revisor)

```bash
git fetch origin
git checkout nombre-de-la-rama
# Ejemplo: python -m prueba_tecnica_ds.dataset