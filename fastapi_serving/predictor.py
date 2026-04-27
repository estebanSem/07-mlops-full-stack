import threading
import time
from mlflow.client import MlflowClient
import pandas as pd
import mlflow
import pandas as pd
from .config import MODEL_URI, MLFLOW_TRACKING_URI
from preprocessing.functions import add_income_per_age


class Predictor:
    def __init__(self):
        self.model = None
        self.model_uri = None
        self.current_version = None
        self._lock = threading.Lock()          # garantiza swap atómico
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        self._load_model()

    def _load_model(self):
        """Carga el modelo y detecta si hay una versión nueva"""
        try:
            client = MlflowClient()
            version_info = client.get_model_version_by_alias("study_esp", "champion")
            new_version = version_info.version

            if new_version != self.current_version:
                print(f'🔄 Nuevo modelo detectado: v{new_version}')
                new_model = mlflow.pyfunc.load_model(MODEL_URI)
                with self._lock:               # swap atómico
                    self.model = new_model
                    self.current_version = new_version
                print(f'✅ Modelo v{new_version} cargado')
            else:
                print(f'✅ Modelo v{self.current_version} — sin cambios')
        except Exception as e:
            print(f'❌ Error cargando modelo: {e}')
            if self.current_version is None:
                raise

    def start_polling(self, interval: int = 60):
        """Comprueba si hay modelo nuevo cada X segundos"""
        def poll():
            while True:
                time.sleep(interval)
                try:
                    self._load_model()
                except Exception as e:
                    print(f'❌ Error en polling: {e}')

        thread = threading.Thread(target=poll, daemon=True)  # daemon=True: muere con el proceso
        thread.start()
        print(f'🔍 Polling iniciado — comprobando cada {interval}s')

    def predict(self, data: pd.DataFrame) -> list:
        with self._lock:                       # usa el lock también al predecir
            #processed_data = add_income_per_age(data)
            return self.model.predict(data).tolist()