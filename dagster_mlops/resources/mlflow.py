# dagster_mlops/resources/mlflow.py (CORREGIDO para MLflow 3.10)

from dagster import ConfigurableResource
import mlflow as _mlflow
from mlflow import MlflowClient  # <-- Importar desde la raiz en MLflow 3.x

class MLflowResource(ConfigurableResource):
    tracking_uri: str
    experiment: str

    def get_client(self):
        _mlflow.set_tracking_uri(self.tracking_uri)
        _mlflow.set_experiment(self.experiment)
        return _mlflow

    def get_registry_client(self) -> MlflowClient:
        # Cliente configurado para operaciones del Model Registry
        return MlflowClient(tracking_uri=self.tracking_uri)