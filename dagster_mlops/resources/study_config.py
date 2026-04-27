from dagster import Config
from typing  import Any, Dict

class StudyConfig(Config):

    n_trials:        int            = 50
    run_name:        str            = "Optuna_Study"
    experiment_name: str            = "07-mlflow-dagster-dvc"
    param_grid:      Dict[str, Any] = {}
