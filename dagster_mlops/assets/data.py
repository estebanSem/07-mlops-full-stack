# SCIKIT-LEARN

from sklearn.model_selection    import train_test_split

# SRC
from src.utils.feature_engeneering    import FeatureEngineer
from src.utils.processing             import get_binary_cols, get_more_two_values_cols, get_one_value_col
from src.utils.data_loader            import create_df, build_params_from_grid, get_dataset_hash
from src.utils.parser                 import YamlParser

# DAGSTER_MLOPS
from dagster_mlops.resources.study_config   import StudyConfig
from dagster_mlops.resources.dvc_io_manager import DVCPandasIOManager
from dagster_mlops.resources.mlflow         import MLflowResource

# MLFLOW
from mlflow.models.signature    import infer_signature
from mlflow.client              import MlflowClient

# PREPROCESSING
from preprocessing.functions import add_income_per_age

# PATHLIB
from pathlib import Path

# DAGSTER
from dagster import AssetExecutionContext, asset

# IMPORTS
import pandas as pd
import numpy as np

YAML_FILE = Path(__file__).resolve().parent.parent.parent / "config.yaml"
yaml_parser = YamlParser()
CONFIG = yaml_parser.load_yaml(YAML_FILE)

@asset(io_manager_key="dvc_io")
def raw_data(context: AssetExecutionContext) -> pd.DataFrame:
    """Carga el dataset original"""

    try:
        data = create_df("raw_data")
        context.log.info("-------------- Dataset cargado correctamente --------------")
        return data

    except ValueError as err:

        return(f"Error al cargar el dataset: {err}")


@asset(io_manager_key="mem_io_manager")
def split_data(raw_data: pd.DataFrame) -> dict:
    X = raw_data.drop(columns=[CONFIG['features']['target']])
    y = raw_data[CONFIG['features']['target']].map({'Yes': 1, 'No': 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,       # importante en clasificación
        random_state=42
    )

    return {
        "X_train": X_train,
        "X_test":  X_test,
        "y_train": y_train,
        "y_test":  y_test
    }

@asset(group_name='data_preparation')
def features(raw_data: pd.DataFrame) -> pd.DataFrame:
    # La lógica ahora vive en un módulo reutilizable
    return add_income_per_age(raw_data)

@asset() 
def columns_definition(context: AssetExecutionContext, raw_data: pd.DataFrame) -> dict:
    """ Defino las variables para el preprocesador """

    one_value_cols    = get_one_value_col(raw_data)
    binary_cols       = get_binary_cols(raw_data)
    dummies           = get_more_two_values_cols(raw_data)
    extra_cols        = ['DailyRate','MonthlyRate','HourlyRate','EmployeeNumber','JobLevel','YearsInCurrentRole','TotalWorkingYears']
    log_cols          = ['MonthlyIncome']

    all_numeric_cols  = raw_data.select_dtypes(include=[np.number]).columns.tolist()

    # 2. defino las columnas que van a Scaling: Son numéricas, pero NO están en log_cols ni en las que borramos
    num_cols = [
        col for col in all_numeric_cols
        if col not in log_cols
        and col not in extra_cols
        and col not in one_value_cols
        and col not in binary_cols
        and col not in ['Attrition']
    ]

    shap_drop_columns = ['Income_per_Year','YearsAtCompany','TrainingTimesLastYear',
                         'YearsWithCurrManager','RelationshipSatisfaction','PerformanceRating',
                         'PercentSalaryHike','Gender','Education'
                        ]
    
    context.log.info("-------------- Columnas definidas correctamente --------------")

    return{
        'one_value_cols' : one_value_cols,
        'binary_cols' : binary_cols,
        'dummies' : dummies,
        'log_cols' : log_cols,
        'extra_cols' : extra_cols,
        'num_cols' : num_cols,
        'shap_drop_columns' : shap_drop_columns
    }