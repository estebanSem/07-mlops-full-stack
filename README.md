# 07 · MLflow + DVC + Dagster Integration

Pipeline de Machine Learning para predicción de rotación de empleados (IBM HR Attrition), con optimización de hiperparámetros mediante Optuna, tracking de experimentos con MLflow, versionado de datos con DVC y orquestación con Dagster.

---

## Tabla de Contenidos

- [Estructura del Proyecto](#estructura-del-proyecto)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Configuración](#configuración)
- [Ejecución](#ejecución)
- [Assets de Dagster](#assets-de-dagster)
- [Experimentos con MLflow](#experimentos-con-mlflow)
- [Versionado de Datos con DVC](#versionado-de-datos-con-dvc)
- [Lanzamiento Programático de Runs](#lanzamiento-programático-de-runs)
- [Reproducibilidad](#reproducibilidad)

---

## Estructura del Proyecto

```
07-mlflow-dvc-dagster-integration/
│
├── src/                          # Módulos auxiliares
│   ├── feature_engeneering.py    # Clase FeatureEngineer (nuevas features)
│   ├── processing.py             # Funciones de clasificación de columnas
│   ├── data_loader.py            # Carga de datos y hash del dataset
│   ├── dvc_io_manager.py         # Control de DVC
│   ├── loader.py                 # Carga datos en CSV (CsvLoader)
│   ├── extractor.py              # Extractor de CSV (CsvExtractor)
│   ├── parser.py                 # Lector de YAML (YamlParser)
│   └── study_config.py           # Clase StudyConfig (Dagster Config)
│
├── data/
│   └── raw.csv
│       
│
├── mlruns/                       # Experimentos de MLflow (local)
│
├── .dvc/                         # Configuración de DVC
│   ├── config                    # Remote storage (Google Drive)
│   └── config.local              # Credenciales locales (no commiteado)
│
├── ml_pipeline.py                # Assets de Dagster (pipeline principal)
├── launch_runs.py                # Script de lanzamiento programático
├── runs.yaml                  # Configuraciones de los experimentos
├── config.yaml                   # Configuración global del proyecto
├── pyproject.toml                # Dependencias del proyecto
└── README.md
```

---

## Requisitos

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (gestor de paquetes)
- Google Drive (para el remote de DVC)

---

## Instalación

```bash
# 1. Clona el repositorio
git clone <url-del-repo>
cd 07-mlflow-dvc-dagster-integration

# 2. Crea el entorno virtual e instala dependencias
uv sync

# 3. Activa el entorno
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# 4. Descarga los datos desde el remote de DVC
dvc pull
```

---

## Configuración

### `config.yaml` — Configuración global

```yaml
paths:
    data:
        raw_data: 'data/raw.csv'
        dvc_data: 'data/raw.csv.dvc'
    trials:
        optuna_trials: 'trials/optuna_trials.csv'

features:
    target: 'Attrition'

params:

    mlflow:
        experiment_name: '07-mlflow-dagster-dvc'
        optuna_study: 'IBM_optuna_study'

    model:
        type: 'LogisticRegression'
        best_model_run: 'best_model_final'
        model_name: "attrition_IBM_model"
        alias:
            champ: 'Champion'
            chall: 'Challenger'
```

### `runs.yaml` — Configuraciones de experimentos

Define los runs que se lanzarán programáticamente. Cada run puede tener distinto número de trials y rangos de búsqueda:

```yaml
runs:
  - run_name: "experimento_v1"
    config:
      ops:
        hp_optimization_study:
          config:
            n_trials: 50
            experiment_name: "07-mlflow-dagster-dvc-v1"
            param_grid:
              C:
                type: float
                low: 0.01
                high: 100.0
                log: true
              penalty:
                type: categorical
                choices: ["l1", "l2", "elasticnet"]
              max_iter:
                type: int
                low: 100
                high: 1000
              class_weight:
                type: categorical
                choices: [null, "balanced"]

  - run_name: "experimento_v2"
    config:
      ops:
        hp_optimization_study:
          config:
            n_trials: 100
            experiment_name: "07-mlflow-dagster-dvc-v2"
            param_grid:
              C:
                type: float
                low: 0.001
                high: 1000.0
                log: true
              penalty:
                type: categorical
                choices: ["l1", "l2", "elasticnet"]
              max_iter:
                type: int
                low: 200
                high: 2000
              class_weight:
                type: categorical
                choices: [null, "balanced"]

  - run_name: "experimento_v3"
    config:
      ops:
        hp_optimization_study:
          config:
            n_trials: 25
            experiment_name: "07-mlflow-dagster-dvc-v3"
            param_grid:
              C:
                type: float
                low: 0.1
                high: 10.0
                log: true
              penalty:
                type: categorical
                choices: ["l2"]
              max_iter:
                type: int
                low: 100
                high: 500
              class_weight:
                type: categorical
                choices: [null, "balanced"]
```

---

## Ejecución

### 1. Arrancar el servidor de Dagster

```bash
uv run dagster dev
```

Abre el navegador en `http://localhost:3000` para acceder a la UI de Dagster.

### 2. Arrancar el servidor de MLflow

```bash
uv run mlflow ui
```

Abre el navegador en `http://localhost:5000` para acceder a la UI de MLflow.

### 3. Lanzar los experimentos programáticamente

```bash
# Con el servidor de Dagster corriendo:
uv run launch_runs.py
```

Esto lanzará secuencialmente todos los runs definidos en `runs.yaml`, esperando a que cada uno termine antes de lanzar el siguiente.

---

## Assets de Dagster

El pipeline está compuesto por los siguientes assets, que se ejecutan en orden:

```
raw_data
    │
    ▼
columns_definition
    │
    ▼
build_pipeline
    │
    ▼
hp_optimization_study   ←── StudyConfig (n_trials, param_grid, experiment_name)
    │
    ▼
candidate_model
    │
    ▼
promote_model
```

| Asset | Descripción |
|---|---|
| `raw_data` | Carga el dataset original. Versionado con DVC. |
| `columns_definition` | Clasifica las columnas del dataset (numéricas, categóricas, binarias, etc.) |
| `build_pipeline` | Construye el pipeline de sklearn (preprocesado + modelo) |
| `hp_optimization_study` | Optimización de hiperparámetros con Optuna. Registra cada trial en MLflow. |
| `candidate_model` | Entrena el modelo final con los mejores hiperparámetros y lo registra en el MLflow Model Registry. |
| `promote_model` | Asigna los alias **Champion** y **Challenger** según la AUC-ROC. |

---

## Experimentos con MLflow

Cada ejecución genera la siguiente jerarquía en MLflow:

```
Experimento: "07-mlflow-dagster-dvc-v1"
│
└── Run: "experimento_v1"              ← run padre
        │
        ├── Run: "trial_0"             ← nested (cada trial de Optuna)
        ├── Run: "trial_1"
        └── ...
```

### Métricas registradas por trial

Cada trial registra la media y desviación estándar sobre los 5 folds de validación cruzada:

| Métrica | Descripción |
|---|---|
| `accuracy_mean` / `accuracy_std` | Exactitud media y varianza |
| `f1_mean` / `f1_std` | F1-score medio y varianza |
| `precision_mean` / `precision_std` | Precisión media y varianza |
| `recall_mean` / `recall_std` | Recall medio y varianza |
| `auc_mean` / `auc_std` | AUC-ROC medio y varianza ← métrica de optimización |

### Tags de reproducibilidad

| Tag | Descripción |
|---|---|
| `dataset_version` | Hash del dataset en DVC |
| `dataset_file` | Ruta al fichero de datos |
| `model_type` | Tipo de modelo (LogisticRegression) |
| `n_splits_cv` | Número de folds de CV |
| `random_state` | Semilla aleatoria |

---

## Versionado de Datos con DVC

### Configuración del remote (Google Drive)

```bash
# Añadir el remote
dvc remote add -d gdrive_remote gdrive://<ID_CARPETA_GOOGLE_DRIVE>

# Configurar credenciales OAuth propias (evita el bloqueo de Google)
dvc remote modify gdrive_remote gdrive_client_id "TU_CLIENT_ID"
dvc remote modify --local gdrive_remote gdrive_client_secret "TU_CLIENT_SECRET"
```

### Operaciones habituales

```bash
# Subir datos al remote
dvc push

# Descargar datos del remote
dvc pull

# Ver estado de los datos
dvc status
```

### Restaurar un dataset asociado a un experimento

```bash
# 1. Consulta el hash del dataset en MLflow
#    MLflow UI → Experimento → Run → Tags → dataset_version

# 2. Restaura el commit de git correspondiente
git checkout <commit_hash>

# 3. Restaura el dataset exacto
dvc checkout
```

---

## Lanzamiento Programático de Runs

`launch_runs.py` lee `runss.yaml` y lanza los runs secuencialmente usando la API de Dagster:

```python
uv run launch_runs.py
```

El script espera a que cada run termine (SUCCESS / FAILURE) antes de lanzar el siguiente, consultando el estado cada 10 segundos. Si un run falla, el script se detiene y no lanza los siguientes.

```
lanza experimento_v1
        │
        └── polling cada 10s
                │
            SUCCESS ──→ lanza experimento_v2
                │
            SUCCESS ──→ lanza experimento_v3
                │
            FAILURE ──→ stop
```

---

## Reproducibilidad

Para reproducir un experimento concreto:

```bash
# 1. Localiza el run en MLflow y anota el tag dataset_version
mlflow ui  # http://localhost:5000

# 2. Restaura el dataset
git checkout <commit_hash>
dvc checkout

# 3. Lanza el experimento con la misma configuración
uv run launch_runs.py
```

Todos los elementos necesarios para la reproducción están registrados en MLflow: hiperparámetros, métricas, versión del dataset, semilla aleatoria, número de folds y firma del modelo.
