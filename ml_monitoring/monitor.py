import os
import time
import requests
import pandas as pd
from datetime import datetime
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.metrics import ValueDrift, DriftedColumnsCount
from evidently.ui.workspace import Workspace
import yaml

from ml_monitoring.mailer import send_drift_notification 

PREDICTIONS_LOG = os.getenv("PREDICTIONS_LOG", "/logs/predictions.csv")
REFERENCE_DATA  = os.getenv("REFERENCE_DATA", "/app/data/raw_data.csv")
WORKSPACE_DIR   = os.getenv("WORKSPACE_DIR", "/workspace")
DAGSTER_URL     = os.getenv("DAGSTER_URL", "http://dagster:3000")
CHECK_INTERVAL  = int(os.getenv("CHECK_INTERVAL", "120"))
CONFIG_RUNS     = os.getenv("CONFIG_PATH", "/app/dagster_run_v1.yaml")

FEATURE_COLS = ["Age", "MonthlyIncome"]


def get_or_create_project(workspace: Workspace, name: str):
    for project in workspace.list_projects():
        if project.name == name:
            return project
    project = workspace.create_project(name)
    project.description = "Monitorización del modelo de churn"
    project.save()
    return project


def build_report(reference_df: pd.DataFrame, production_df: pd.DataFrame):
    report = Report(metrics=[
        DataDriftPreset(columns=FEATURE_COLS),
        DataSummaryPreset(columns=FEATURE_COLS),
        ValueDrift(column="Age"),
        ValueDrift(column="MonthlyIncome"),
        DriftedColumnsCount(),
    ])
    
    snapshot = report.run(
        reference_data=reference_df[FEATURE_COLS],
        current_data=production_df[FEATURE_COLS],
    )
    return snapshot


def drift_detected(snapshot) -> bool:
    results = snapshot.dict()
    print(f"Results: {results}")
    for metric in results["metrics"]:
        if "DriftedColumnsCount" in metric.get("metric_name", ""):
            drifted = metric["value"]["count"]  # ← estructura correcta
            total = len(FEATURE_COLS)
            print(f"   Columnas con drift: {drifted}/{total}")
            return drifted > 0
    return False


def trigger_retraining() -> bool:
    try:
        with open(CONFIG_RUNS) as f:
            run_config = yaml.safe_load(f)
        response = requests.post(
            f"{DAGSTER_URL}/graphql",
            json={
                "query": """
                    mutation LaunchRun($runConfig: RunConfigData!) {
                        launchRun(executionParams: {
                            selector: {
                                jobName: "full_pipeline_job"
                                repositoryName: "__repository__"
                                repositoryLocationName: "dagster_mlops.assets.definitions"
                            }
                            runConfigData: $runConfig
                        }) {
                            __typename
                            ... on LaunchRunSuccess {
                                run { runId }
                            }
                            ... on PythonError {
                                message
                            }
                        }
                    }
                """,
                "variables" : { "runConfig" : run_config }
            },
            timeout=10
        )
        print("Respuesta Dagster:", response.json()) 
        run_id = response.json()["data"]["launchRun"]["run"]["runId"]
        print(f"🚀 Reentrenamiento lanzado — run_id: {run_id}")
        return True
    except Exception as e:
        print(f"❌ Error lanzando reentrenamiento: {e}")
        return False


def run_monitoring():
    # Imprime en consola que el monitor ha arrancado y el intervalo de refresco
    print(f"🔍 Monitor iniciado — comprobando cada {CHECK_INTERVAL}s")

    # Muestra la ruta del archivo de referencia (los datos con los que se entrenó el modelo)
    print(REFERENCE_DATA)
    
    # Bucle de bloqueo: no avanza hasta que el archivo de referencia exista en el sistema
    while not os.path.exists(REFERENCE_DATA):
        print("⏳ Esperando datos de referencia...")
        time.sleep(10) # Espera 10 segundos antes de volver a comprobar

    # Carga los datos históricos/entrenamiento en un DataFrame de Pandas
    reference_df = pd.read_csv(REFERENCE_DATA)
    print(f"✅ Datos de referencia cargados: {len(reference_df)} filas")

    # Inicializa el Workspace de Evidently (donde se guardan los proyectos y reportes)
    workspace = Workspace(WORKSPACE_DIR)
    
    # Obtiene el proyecto existente o crea uno nuevo llamado "churn_monitoring" en el workspace
    project = get_or_create_project(workspace, "churn_monitoring")
    
    # Bandera de control para no enviar correos de alerta infinitos si el drift persiste
    retraining_triggered = False

    # Bucle infinito de monitoreo activo
    while True:
        try:
            # Comprueba si existe el archivo donde la API/App guarda las predicciones en tiempo real
            if not os.path.exists(PREDICTIONS_LOG):
                print("⏳ Sin predicciones todavía...")
            else:
                # Carga las predicciones recolectadas hasta el momento
                production_df = pd.read_csv(PREDICTIONS_LOG)

                # Si hay pocos datos, no es estadísticamente significativo calcular drift
                if len(production_df) < 10:
                    print(f"⏳ Solo {len(production_df)} predicciones — mínimo 10")
                else:
                    # Inicia el cálculo de métricas comparando referencia vs producción
                    print(f"📊 Generando report con {len(production_df)} predicciones...")
                    
                    # Genera el objeto Snapshot de Evidently con las métricas de drift
                    snapshot = build_report(reference_df, production_df)
                    
                    # Guarda el resultado en el Dashboard de la UI de Evidently
                    workspace.add_run(project.id, snapshot)

                    # Lógica de decisión: ¿Han cambiado demasiado los datos?
                    if drift_detected(snapshot):
                        print(f"⚠️  [{datetime.now().strftime('%H:%M:%S')}] DRIFT DETECTADO")
                        
                        # Si no hemos enviado una alerta todavía para este episodio de drift
                        if not retraining_triggered:
                            send_drift_notification() # Envía correo (MailHog) o activa reentrenamiento
                            retraining_triggered = True # Bloquea futuros envíos de alerta
                        else:
                            # Log para debug: confirma que la alerta ya fue enviada
                            print(retraining_triggered)
                            print("Reentrenamiento ya lanzado - esperando nuevo modelo")
                    else:
                        # Si los datos vuelven a la normalidad, resetea la bandera para futuras alertas
                        print(f"✅ [{datetime.now().strftime('%H:%M:%S')}] Sin drift")
                        retraining_triggered = False

        except Exception as e:
            # Captura cualquier error (archivo corrupto, fallo de red, etc.) para que el monitor no muera
            print(f"❌ Error en monitorización: {e}")

        # Pausa el hilo durante el tiempo definido en el intervalo antes de la siguiente comprobación
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    try:
        run_monitoring()
    except Exception as e:
        import traceback
        print(f"❌ Error fatal en monitor: {e}")
        traceback.print_exc()