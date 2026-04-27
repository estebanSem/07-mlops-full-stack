# fastapi_serving/config.py

import os
from pathlib import Path
from dotenv import load_dotenv

from src.utils.parser import YamlParser

load_dotenv()

YAML_FILE = Path(__file__).resolve().parent.parent / "config.yaml"
yaml_parser = YamlParser()
CONFIG = yaml_parser.load_yaml(YAML_FILE)

model_name = CONFIG['params']['model']['model_name']
champion = CONFIG['params']['model']['alias']['champ']

# Apunta al alias 'champion' del modelo que promueve nuestro pipeline de Dagster
MODEL_URI = os.getenv("MODEL_URI", f"models:/{model_name}@{champion}")
# Apunta a la misma base de datos de tracking que usa Dagster
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
APP_VERSION = os.getenv('APP_VERSION', '0.1.0')