# 07 · MLops Full Stack

Stack completo de MLOps para predicción de rotación de empleados (IBM HR Attrition). Incluye orquestación de pipelines con Dagster, optimización de hiperparámetros con Optuna, tracking de experimentos con MLflow, versionado de datos con DVC, servicio API de predicciones en FastAPI y monitorización con Evidently.

---

## Tabla de Contenidos

- [Descripción General](#descripción-general)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Configuración](#configuración)
- [Ejecución](#ejecución)
- [Componentes del Stack](#componentes-del-stack)
  - [Orquestación con Dagster](#orquestación-con-dagster)
  - [Tracking con MLflow](#tracking-con-mlflow)
  - [API de Predicciones](#api-de-predicciones)
  - [Monitorización con Evidently](#monitorización-con-evidently)
- [Versionado de Datos con DVC](#versionado-de-datos-con-dvc)
- [Lanzamiento Programático de Runs](#lanzamiento-programático-de-runs)
- [Docker Compose](#docker-compose)
- [Reproducibilidad](#reproducibilidad)

---

## Descripción General

Este proyecto implementa un stack completo de MLOps para un problema de clasificación binaria (predicción de churn de empleados). El flujo incluye:

1. **Ingesta y versionado de datos** con DVC
2. **Orquestación del pipeline** con Dagster
3. **Optimización de hiperparámetros** con Optuna
4. **Tracking de experimentos** con MLflow
5. **Servicio de predicciones** con FastAPI
6. **Monitorización en tiempo real** con Evidently
7. **Contenerización completa** con Docker Compose

---

## Estructura del Proyecto

```
07-mlops-full-stack/
│
├── dagster_mlops/                   # Orquestación del pipeline
│   ├── __init__.py
│   ├── assets/
│   │   ├── __init__.py
│   │   ├── data.py                  # Asset: carga de datos
│   │   ├── ml_pipeline.py           # Assets: preprocesado, optimización, entrenamiento
│   │   └── definitions.py           # Definiciones principales de Dagster
│   └── resources/
│       ├── __init__.py
│       ├── dvc_io_manager.py        # IO Manager para DVC
│       ├── mlflow.py                # Recurso de MLflow
│       └── study_config.py          # Configuración de Optuna StudyConfig
│
├── fastapi_serving/                 # Servicio API de predicciones
│   ├── __init__.py
│   ├── app.py                       # Aplicación FastAPI
│   ├── config.py                    # Configuración de la API
│   ├── logger.py                    # Logger de predicciones
│   ├── predictor.py                 # Carga y predicción con MLflow
│   └── schemas.py                   # Esquemas Pydantic
│
├── ml_monitoring/                   # Monitorización con Evidently
│   ├── __init__.py
│   ├── approval_api.py              # API de aprobación de modelos
│   ├── mailer.py                    # Sistema de notificaciones por email
│   ├── monitor.py                   # Monitor de drift
│   └── start.sh                     # Script de inicio del monitor
│
├── preprocessing/                   # Funciones de preprocesamiento
│   ├── __init__.py
│   └── functions.py                 # Funciones auxiliares
│
├── src/                             # Módulos auxiliares
│   ├── launch_runs.py               # Lanzador programático de runs
│   └── utils/
│       ├── data_loader.py           # Carga de datos y hash MD5
│       ├── extractors.py            # Extractores de datos
│       ├── feature_engeneering.py   # Clase FeatureEngineer
│       ├── loader.py                # CsvLoader
│       ├── parser.py                # YamlParser
│       └── processing.py            # Clasificación de columnas
│
├── data/
│   ├── raw.csv                      # Dataset principal
│   ├── raw.csv.dvc                  # Control de versión DVC
│   └── raw_data.csv.dvc             # Control de versión alternativo
│
├── scripts/
│   └── simulate_drift.py            # Script para simular data drift
│
├── practicas-guiadas/               # Notebooks educativos
│   ├── pg_dockerizacion.ipynb
│   ├── pg_model_serving.ipynb
│   ├── pg_monitorizacion.ipynb
│   └── pg_reentrenamiento.ipynb
│
├── Dockerfile.dagster              # Imagen Docker para Dagster
├── Dockerfile.evidently            # Imagen Docker para Evidently/Monitoring
├── Dockerfile.mlflow               # Imagen Docker para MLflow
├── Dockerfile.serving              # Imagen Docker para FastAPI
├── docker-compose.yml              # Orquestación de contenedores
│
├── config.yaml                     # Configuración global del proyecto
├── dagster_run_v1.yaml             # Configuración de Dagster
├── runs.yaml                       # Definiciones de runs programáticos
├── pyproject.toml                  # Dependencias del proyecto
├── main.py                         # Punto de entrada principal
└── README.md
```

---

## Requisitos

- **Python**: 3.11 o superior (< 3.13)
- **[uv](https://github.com/astral-sh/uv)**: Gestor de paquetes moderno
- **Docker & Docker Compose**: Para levantar el stack completo
- **Git**: Para control de versiones
- **Google Drive**: Para el remote de DVC (opcional)

### Dependencias principales

El proyecto utiliza las siguientes librerías (ver [pyproject.toml](pyproject.toml) para la lista completa):

```
pandas ≥ 2.3.3
scikit-learn ≥ 1.8.0
dagster ≥ 1.12.18
mlflow ≥ 3.10.0
optuna ≥ 4.7.0
dvc ≥ 3.67.0
fastapi ≥ 0.135.1
uvicorn ≥ 0.41.0
evidently ≥ 0.7.21
```

---

## Instalación

### Opción 1: Instalación local con `uv`

```bash
# 1. Clona el repositorio
git clone <url-del-repo>
cd 07-mlops-full-stack

# 2. Instala el entorno con uv
uv sync

# 3. Activa el entorno virtual
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# 4. (Opcional) Descarga los datos desde el remote de DVC
dvc pull
```

### Opción 2: Con Docker Compose

```bash
# 1. Clona el repositorio
git clone <url-del-repo>
cd 07-mlops-full-stack

# 2. Construye e inicia los contenedores
docker-compose up -d

# 3. Accede a los servicios
# - Dagster UI: http://localhost:3000
# - MLflow UI: http://localhost:5000
# - FastAPI: http://localhost:8000
# - Evidently: http://localhost:8001
```

---

## Configuración

### `config.yaml` — Configuración global

Define los parámetros principales del proyecto:

```yaml
paths:
    data:
        raw_data: 'data/raw.csv'      # Ruta al dataset principal
        dvc_data: 'data/raw.csv.dvc'  # Archivo de control de DVC

features:
    target: 'Attrition'               # Columna objetivo

params:
    mlflow:
        experiment_name: 'study_esp'  # Nombre del experimento en MLflow
        optuna_study: 'IBM_optuna_study'

    model:
        type: 'LogisticRegression'    # Tipo de modelo
        best_model_run: 'best_model_final'
        model_name: "study_esp"       # Nombre en el Model Registry
        alias:
            champ: 'champion'         # Alias para modelo campeón
            chall: 'challenger'       # Alias para modelo retador
```

### `runs.yaml` — Configuraciones de experimentos

Define los runs que se lanzarán programáticamente. Cada run puede tener distintos hiperparámetros:

```yaml
runs:
  - run_name: "experimento_v1"
    config:
      ops:
        hp_optimization_study:
          config:
            n_trials: 50
            experiment_name: "study_esp_v1"
            param_grid:
              C:
                type: float
                low: 0.01
                high: 100.0
                log: true
              # ... más parámetros
```

### `dagster_run_v1.yaml` — Configuración de Dagster

Configura el comportamiento de la ejecución de dagster:

```yaml
# Configuración específica de Dagster
```

---

## Ejecución

### Opción 1: Ejecución local

#### 1. Arrancar Dagster

```bash
# Inicia el servidor de Dagster en http://localhost:3000
uv run dagster dev
```

Accede a la UI en `http://localhost:3000` para visualizar y ejecutar los assets.

#### 2. Arrancar MLflow (en otra terminal)

```bash
# Inicia el servidor de MLflow en http://localhost:5000
uv run mlflow ui
```

Accede a la UI en `http://localhost:5000` para ver experimentos y runs.

#### 3. Lanzar experimentos programáticamente (en otra terminal)

```bash
# Lanza los runs definidos en runs.yaml de forma secuencial
uv run main.py
```

Este script ejecutará cada run y esperará a que termine antes de lanzar el siguiente.

#### 4. Iniciar la API de predicciones (en otra terminal)

```bash
# Con Dagster y MLflow corriendo, inicia la API en http://localhost:8000
cd fastapi_serving
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Accede a la documentación interactiva en `http://localhost:8000/docs`.

#### 5. Iniciar monitorización con Evidently (en otra terminal)

```bash
# Monitoriza el modelo en producción
cd ml_monitoring
bash start.sh
```

Accede a la UI de Evidently en `http://localhost:8001` y la API de aprobación en `http://localhost:8002`.

### Opción 2: Ejecución con Docker Compose

```bash
# Inicia todos los servicios en contenedores
docker-compose up -d

# Verifica el estado de los servicios
docker-compose ps

# Ver logs en tiempo real
docker-compose logs -f dagster
docker-compose logs -f mlflow
docker-compose logs -f api

# Detener los servicios
docker-compose down
```

**Servicios disponibles:**
- **Dagster UI**: http://localhost:3000
- **MLflow UI**: http://localhost:5000
- **FastAPI**: http://localhost:8000
- **Evidently**: http://localhost:8001
- **Approval API**: http://localhost:8002
- **Mailhog (SMTP)**: http://localhost:8025

---

## Componentes del Stack

### Orquestación con Dagster

Dagster orquesta todo el pipeline de ML. Los assets se ejecutan en el siguiente orden:

```
raw_data (DVC)
    │
    ▼
columns_definition
    │
    ▼
build_pipeline
    │
    ▼
hp_optimization_study   ← Optuna (Optimización de hiperparámetros)
    │
    ▼
candidate_model         ← Entrenamiento con mejores hiperparámetros
    │
    ▼
promote_model           ← Asignación de aliases (Champion/Challenger)
```

| Asset | IO Manager | Descripción |
|---|---|---|
| `raw_data` | DVC | Carga el dataset IBM HR Attrition. Versionado con DVC. |
| `columns_definition` | Memory | Clasifica columnas: numéricas, categóricas, binarias, etc. |
| `build_pipeline` | Memory | Construye pipeline de sklearn: preprocesado + LogisticRegression |
| `hp_optimization_study` | Memory | Optimiza hiperparámetros con Optuna (Bayesian Search). Registra trials en MLflow. |
| `candidate_model` | MLflow | Entrena modelo final con mejores HP. Lo registra en Model Registry. |
| `promote_model` | MLflow | Asigna aliases **champion** y **challenger** basándose en AUC-ROC. |

### Tracking con MLflow

Cada ejecución genera la siguiente estructura en MLflow:

```
Experimento: "study_esp"
│
└── Run: "experimento_v1"           ← run padre (configuración general)
        │
        ├── Run: "trial_0"          ← nested runs (cada trial de Optuna)
        ├── Run: "trial_1"
        ├── Run: "trial_2"
        └── ...
```

**Métricas por trial (5-fold CV):**
- `accuracy_mean` / `accuracy_std`
- `f1_mean` / `f1_std`
- `precision_mean` / `precision_std`
- `recall_mean` / `recall_std`
- `auc_mean` / `auc_std` ← **métrica de optimización**

**Tags de reproducibilidad:**
- `dataset_version`: Hash MD5 del dataset
- `dataset_file`: Ruta al fichero
- `model_type`: LogisticRegression
- `n_splits_cv`: Número de folds (5)
- `random_state`: Semilla aleatoria

### API de Predicciones

FastAPI expone un servicio REST para hacer predicciones:

```python
# Ejemplo de predicción
POST /predict HTTP/1.1
Content-Type: application/json

{
    "Age": 35,
    "MonthlyIncome": 5000,
    "YearsAtCompany": 5,
    # ... otros features
}

# Respuesta
{
    "prediction": 0,  # 0 = no churn, 1 = churn
    "probability": 0.85,
    "model_uri": "models:/study_esp@champion"
}
```

**Endpoints:**
- `POST /predict`: Realiza una predicción
- `GET /health`: Verifica el estado de la API
- `GET /model-info`: Información del modelo cargado

**Logger de predicciones:**
Todas las predicciones se registran en `/logs/predictions.csv` para auditoría y monitorización.

### Monitorización con Evidently

Detecta data drift y deviations en los features principales:

- **Features monitoreados**: Age, MonthlyIncome
- **Métrica**: KL-divergence (comparado con distribución de referencia)
- **Frecuencia**: Cada 2 minutos (configurable en env)
- **Alertas**: Notificaciones por email cuando se detecta drift

**Workflow de aprobación:**
1. Evidently detecta drift → genera report
2. Se envía notificación por email
3. Data Scientists aprueban/rechazan en la Approval API (`/approve`)
4. Si aprueba → nuevo entrenamiento automático en Dagster

---

## Versionado de Datos con DVC

DVC permite versionar datos de forma similar a Git:

### Configuración del remote (Google Drive)

```bash
# Añadir el remote (asume que tienes la carpeta en Google Drive)
dvc remote add -d gdrive_remote gdrive://<ID_CARPETA_GOOGLE_DRIVE>

# Configurar credenciales OAuth personales (evita bloqueos de Google)
dvc remote modify gdrive_remote gdrive_client_id "TU_CLIENT_ID"
dvc remote modify --local gdrive_remote gdrive_client_secret "TU_CLIENT_SECRET"
```

### Operaciones habituales

```bash
# Subir datos al remote
dvc push

# Descargar datos del remote
dvc pull

# Ver estado actual del versionado
dvc status
```

### Restaurar dataset de un experimento antiguo

```bash
# 1. Consulta el hash en MLflow
#    MLflow UI → Experimento → Run → Tags → dataset_version

# 2. Restaura el commit de git correspondiente
git checkout <commit_hash>

# 3. Restaura el dataset exacto
dvc checkout
```

---

## Lanzamiento Programático de Runs

El script [src/launch_runs.py](src/launch_runs.py) lee `runs.yaml` y lanza experiments secuencialmente:

```bash
# Ejecuta todos los runs definidos en runs.yaml
uv run main.py
```

**Comportamiento:**
1. Lee configuraciones de `runs.yaml`
2. Lanza experiment_v1, espera a que termine (status=SUCCESS/FAILURE)
3. Si SUCCESS → lanza experiment_v2
4. Si FAILURE → detiene y reporta error

El script consulta el estado cada 10 segundos usando la API de Dagster.

---

## Docker Compose

El proyecto incluye un `docker-compose.yml` que orquesta todos los servicios:

### Servicios

| Servicio | Puerto | Descripción |
|---|---|---|
| **postgres** | 5432 | Base de datos para MLflow y Dagster |
| **mlflow** | 5000 | Tracking y Model Registry |
| **dagster** | 3000 | Orquestación del pipeline |
| **api** | 8000 | FastAPI de predicciones |
| **evidently** | 8001 | Monitorización y drift detection |
| **approval-api** | 8002 | API de aprobación de modelos |
| **mailhog** | 8025 | SMTP para notificaciones (test) |

### Volúmenes

- `postgres_data`: Persistencia de PostgreSQL
- `mlartifacts`: Artifacts de MLflow
- `predictions-logs`: Logs de predicciones de la API
- `evidently-workspace`: Workspace de Evidently

### Ejecutar

```bash
# Build e inicia
docker-compose up -d

# Ver logs
docker-compose logs -f

# Incluir volúmenes y rebuilds
docker-compose up -d --build

# Detener
docker-compose down

# Limpiar todo (incluyendo volúmenes)
docker-compose down -v
```

### Variables de entorno

Configura variables en el `docker-compose.yml` o en un `.env`:

```bash
# MLflow
MLFLOW_TRACKING_URI=http://mlflow:5000

# Dagster
DAGSTER_POSTGRES_URI=postgresql://user:password@postgres:5432/mlops_db

# Evidently Monitor
CHECK_INTERVAL=120  # segundos
PREDICTIONS_LOG=/logs/predictions.csv
REFERENCE_DATA=/app/data/raw_data.csv

# Email notifications
SMTP_HOST=mailhog
SMTP_PORT=1025
```

---

## Reproducibilidad

Para reproducir un experiment exactamente igual a uno antiguo:

1. **Localiza el run en MLflow**
   ```
   http://localhost:5000 → Experimento → Run → Tags
   Anota: dataset_version (hash MD5)
   ```

2. **Restaura el dataset exacto**
   ```bash
   git checkout <commit_hash>
   dvc checkout
   ```

3. **Relanza con la misma configuración**
   ```bash
   uv run dagster dev
   # Ejecuta manualmente el job en la UI
   ```

**Información registrada para reproducibilidad:**
- ✅ Hiperparámetros exactos
- ✅ Métricas en 5-fold CV
- ✅ Hash MD5 del dataset
- ✅ Semilla aleatoria (random_state)
- ✅ Número de trials
- ✅ Firma del modelo (input/output schema)
- ✅ Versión de dependencias (pyproject.toml)

---

## Ejemplos de Uso

### Ejemplo 1: Entrenar un modelo

```bash
# 1. Inicia Dagster
uv run dagster dev

# 2. Accede a http://localhost:3000
# 3. Busca el job "full_pipeline_job"
# 4. Haz clic en "Materialize" para ejecutar todo el pipeline
```

### Ejemplo 2: Lanzar especific experiments

```bash
# Edita runs.yaml con tus configuraciones
vi runs.yaml

# Lanza los experiments
uv run main.py
```

### Ejemplo 3: Hacer una predicción

```bash
# API debe estar en ejecución
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "MonthlyIncome": 5000
  }'
```

### Ejemplo 4: Monitorizar el modelo en producción

```bash
# Inicia Evidently
cd ml_monitoring
bash start.sh

# Simula predicciones y drift
python ../scripts/simulate_drift.py

# Accede a http://localhost:8001 para ver los reports
```

---

## Troubleshooting

### Error: `dvc pull` falla

```bash
# Verifica credenciales de Google Drive
dvc remote list
dvc status

# Si el remote no está configurado:
dvc remote add -d gdrive_remote gdrive://<ID>
```

### Error: PostgreSQL no inicia en Docker

```bash
# Limpia volúmenes y reintenta
docker-compose down -v
docker-compose up -d postgres
docker-compose logs postgres
```

### Error: MLflow no puede conectarse a Dagster

```bash
# Verifica que MLFLOW_TRACKING_URI esté configurado
echo $MLFLOW_TRACKING_URI

# Si usas Docker Compose, debería ser:
export MLFLOW_TRACKING_URI=http://mlflow:5000
```

### API no carga el modelo desde MLflow

```bash
# Verifica que el modelo esté registrado en MLflow
# MLflow UI → Models → study_esp → Debe tener alias "champion"

# Si falta, entrena un modelo:
uv run dagster dev
# Ejecuta el pipeline completo
```

---

## Desarrollo y Contribución

### Estructura de branches

- `main`: código en producción
- `dev`: desarrollo
- `feature/*`: features nuevas
- `fix/*`: correcciones

### Testing

```bash
# Ejecuta tests (si los hay)
uv run pytest
```

### Requisitos de código

- Usa type hints
- Documenta functions con docstrings
- Sigue PEP 8 (usa `black` y `ruff`)

---

## Licencia

MIT

---

## Contacto

Para preguntas o issues, abre un issue en el repositorio.
