#Lectura y limpieza inicial
from src.utils.parser                 import YamlParser
from src.utils.extractors             import CsvExtractor
from pathlib                    import Path
from sklearn.ensemble           import RandomForestClassifier
from sklearn.linear_model       import LogisticRegression

import pandas as pd
import joblib
import yaml

YAML_FILE = Path(__file__).resolve().parent.parent.parent / "config.yaml"
yaml_parser = YamlParser()
config = yaml_parser.load_yaml(YAML_FILE)
extractor = CsvExtractor()
  
def create_df(path: str) -> pd.DataFrame :
    """Crea un df del csv que se indica

    Args:
        path (str): ruta del csv

    Returns:
        pd.DataFrame: data
    """
    df = extractor.extract(config['paths']['data'][path])

    return df

def serialize_models(model: LogisticRegression | RandomForestClassifier, file_path: str) -> str:
    """Serializa el modelo, aplicandole el nombre que se le pasa por parametros

    Args:
        model (LogisticRegression | RandomForestClassifier): Modelo(Pipeline)
        file_path (str): ruta

    Returns:
        str: Mensaje de exito o error
    """

    try:
        joblib.dump(model, file_path)
        return f"Modelo {file_path} guardado con éxito"
    except Exception as err:
        return f"Error al guardar el modelo:\n {err}"
    
def build_params_from_grid(trial, param_grid: dict) -> dict:
    """Construye el param grid dinámicamente desde el YAML."""
    params = {}

    # 1. Extraer PENALTY con un .get() por seguridad
    penalty_cfg = param_grid.get('penalty')
    if not penalty_cfg:
        raise ValueError("El param_grid en el YAML debe contener la clave 'penalty'")
    
    penalty = trial.suggest_categorical('penalty', penalty_cfg['choices'])

    # 2. Lógica de Solver compatible
    if penalty == 'elasticnet':
        solver = 'saga'
        params['model__l1_ratio'] = trial.suggest_float('l1_ratio', 0.0, 1.0)
    elif penalty == 'l1':
        solver = 'saga'
    else:
        solver = 'lbfgs'

    params['model__penalty'] = penalty
    params['model__solver'] = solver

    # 3. Iterar por el RESTO de parámetros (evitando duplicar penalty)
    for param_name, options in param_grid.items():
        # Saltamos penalty porque ya lo procesamos arriba manualmente
        # Saltamos l1_ratio si ya lo sugerimos arriba
        if param_name in ['penalty', 'l1_ratio']:
            continue

        kind = options['type']
        if kind == 'float':
            value = trial.suggest_float(
                param_name, options['low'], options['high'], log=options.get('log', False)
            )
        elif kind == 'int':
            value = trial.suggest_int(param_name, options['low'], options['high'])
        elif kind == 'categorical':
            value = trial.suggest_categorical(param_name, options['choices'])
        
        params[f'model__{param_name}'] = value

    return params

def get_dataset_hash(dvc_file: str) -> str:
    """Lee el hash MD5 del archivo .dvc."""
    try:
        with open(dvc_file, 'r') as f:
            dvc_meta = yaml.safe_load(f)
        return dvc_meta['outs'][0]['md5']
    except (FileNotFoundError, KeyError, IndexError):
        return "unknown"