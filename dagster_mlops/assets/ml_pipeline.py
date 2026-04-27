# SCIKIT-LEARN
from sklearn.compose                import ColumnTransformer
from sklearn.discriminant_analysis  import StandardScaler
from sklearn.ensemble           import RandomForestClassifier
from sklearn.linear_model       import LogisticRegression
from sklearn.model_selection    import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics            import precision_score, recall_score, roc_auc_score, f1_score, accuracy_score
from sklearn.pipeline           import FunctionTransformer, Pipeline
from sklearn.preprocessing      import OneHotEncoder, OrdinalEncoder

# SRC
from src.utils.feature_engeneering    import FeatureEngineer
from src.utils.processing             import get_binary_cols, get_more_two_values_cols, get_one_value_col
from src.utils.data_loader            import create_df, build_params_from_grid, get_dataset_hash
from src.utils.parser                 import YamlParser

# DAGSTER_MLOPS
from dagster_mlops.resources.study_config   import StudyConfig
from dagster_mlops.resources.mlflow         import MLflowResource

# MLFLOW
from mlflow.models.signature    import infer_signature
from mlflow.client              import MlflowClient


# PATHLIB
from pathlib import Path

# DAGSTER
from dagster import AssetExecutionContext, asset

# IMPORTS
import optuna
import mlflow
import pandas as pd
import numpy as np



YAML_FILE = Path(__file__).resolve().parent.parent.parent / "config.yaml"
yaml_parser = YamlParser()
CONFIG = yaml_parser.load_yaml(YAML_FILE)

@asset(io_manager_key="mem_io_manager")
def build_pipeline(columns_definition: dict) -> Pipeline:
    """Construye el pipeline de preprocesado + modelo."""

    one_value_cols = columns_definition['one_value_cols']
    extra_cols     = columns_definition['extra_cols']
    log_cols       = columns_definition['log_cols']
    num_cols       = columns_definition['num_cols']
    binary_cols    = columns_definition['binary_cols']
    dummies        = columns_definition['dummies']

    print(binary_cols)

    preprocesador = ColumnTransformer(
        transformers=[
            ('drop_columns', 'drop', one_value_cols + extra_cols),
            ('log_transform', Pipeline([
                ('log',       FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                ('log_scale', StandardScaler())
            ]), log_cols),
            ('robustScale', StandardScaler(),num_cols),
            ('binary_enc', OrdinalEncoder(),binary_cols),
            ('oneHot', OneHotEncoder(drop='first', sparse_output=False,handle_unknown='ignore'), dummies),
        ],
        remainder='passthrough'
    )

    pipeline = Pipeline([
        ('feature_engineering', FeatureEngineer()),
        ('preprocesado', preprocesador),
        ('model', LogisticRegression(random_state=42))
    ])

    return pipeline

@asset(io_manager_key="mem_io_manager")
def hp_optimization_study(context: AssetExecutionContext ,build_pipeline: Pipeline, split_data: dict, config: StudyConfig):
    """Genera un Optuna_Study optimizado"""

    X = split_data["X_train"]
    y = split_data["y_train"]

    mlflow.set_experiment(config.experiment_name)

    def objective_ult(trial):

        # Acumulamos métricas por fold
        fold_metrics = {
            'accuracy':  [],
            'f1':        [],
            'precision': [],
            'recall':    [],
            'auc':    []
        }

        with mlflow.start_run(run_name=f"trial_{trial.number}", nested = True) :

            # obtengo el paramGrid desde el .yaml y los guardo en MLFLOW
            #penalty  = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet'])
            #l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0) if penalty == 'elasticnet' else None

            params = build_params_from_grid(trial, config.param_grid)
            mlflow.log_params(params)

            # defino parametros del Pipeline
            build_pipeline.set_params(**params)

            # validacion cruzada
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            for train_index, val_index in cv.split(X, y):
                X_train, X_val = X.iloc[train_index], X.iloc[val_index]
                y_train, y_val = y.iloc[train_index], y.iloc[val_index]

                build_pipeline.fit(X_train, y_train)
                y_pred = build_pipeline.predict(X_val)
                y_proba = build_pipeline.predict_proba(X_val)[:, 1]

                acc = accuracy_score(y_val, y_pred)
                f1 = f1_score(y_val, y_pred, average='weighted')
                precision = precision_score(y_val, y_pred, average='weighted')
                recall = recall_score(y_val, y_pred, average='weighted')
                auc_roc = roc_auc_score(y_val, y_proba)

                # guardo metricas por trial
                fold_metrics['accuracy'].append(acc)
                fold_metrics['f1'].append(f1)
                fold_metrics['precision'].append(precision)
                fold_metrics['recall'].append(recall)
                fold_metrics['auc'].append(auc_roc)

            # Promedio y std de cada métrica sobre los 5 folds
            mean_metrics = {f"{k}_mean": np.mean(v) for k, v in fold_metrics.items() if None not in v}
            std_metrics  = {f"{k}_std": np.std(v)  for k, v in fold_metrics.items() if None not in v}


            # loggeo las medias de las metricas
            mlflow.log_metrics(mean_metrics)   # f1, accuracy, auc...
            mlflow.log_metrics(std_metrics) 

            # elementos para reproducibilidad
            mlflow.log_param("n_splits_cv", 5)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("dataset_shape", str(X.shape))
            mlflow.log_param("target_col", CONFIG['features']['target'])
            mlflow.set_tag("model_type", CONFIG['params']['model']['type'])
            mlflow.set_tag("trial_number", trial.number)

            return mean_metrics['recall_mean']

    # 5. Ejecuta el estudio dentro de un run padre de MLflow
    with mlflow.start_run(run_name=config.run_name):
        study = optuna.create_study(direction='maximize')
        study.optimize(objective_ult, n_trials=50)

        # version del dataset -- DVC
        dataset_hash = get_dataset_hash(CONFIG['paths']['data']['dvc_data'])
        mlflow.set_tag("dataset_version", dataset_hash)
        mlflow.set_tag("dataset_file", CONFIG['paths']['data']['raw_data'])

        # 6. Al final del estudio, registra los mejores parámetros y el mejor score en el run padre
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_recall", study.best_value)

        context.log.info(f" -- best_recall = {study.best_value}")

        # 7. Guarda el dataframe de trials como un artefacto CSV
        trials_df = study.trials_dataframe()
        trials_df.to_csv(CONFIG['paths']['trials']['optuna_trials'], index=False)
        mlflow.log_artifact(CONFIG['paths']['trials']['optuna_trials'])

    return study

@asset(io_manager_key="mem_io_manager")
def mlflow_run_id(context: AssetExecutionContext, mlflow_resource: MLflowResource) -> str :
    client = mlflow_resource.get_registry_client()

    mlflow.set_tracking_uri(mlflow_resource.tracking_uri)
    mlflow.set_experiment(mlflow_resource.experiment)

    run = client.create_run(
        experiment_id = mlflow.get_experiment_by_name(mlflow_resource.experiment).experiment_id
    )

    run_id = run.info.run_id
    context.log.info(f"MlFlow run_id: {run_id}")

    return run_id

@asset(io_manager_key="mem_io_manager")
def train_model(
    context: AssetExecutionContext, 
    mlflow_run_id: str, 
    mlflow_resource: MLflowResource, 
    build_pipeline: Pipeline, 
    split_data: dict,
    hp_optimization_study
) -> dict:

    mlflow.set_tracking_uri(mlflow_resource.tracking_uri)
    mlflow.set_experiment(mlflow_resource.experiment)

    with mlflow.start_run(run_id=mlflow_run_id):
        X = split_data["X_train"]
        y = split_data["y_train"]

        # Aplica mejores hiperparámetros obtenidos en el study
        best_params = {f'model__{k}': v for k, v in hp_optimization_study.best_params.items()}
        build_pipeline.set_params(**best_params)
        build_pipeline.fit(X, y)

        signature = infer_signature(X, build_pipeline.predict(X))

        mlflow.log_params(hp_optimization_study.best_params)
        mlflow.log_metric("best_auc", hp_optimization_study.best_value)
        mlflow.set_tag("stage", "candidate")
        mlflow.set_tag("model_type", CONFIG['params']['model']['type'])

        # Registra el modelo con versioning en el Model Registry
        model_info = mlflow.sklearn.log_model(
            sk_model=build_pipeline,
            name="model",
            signature=signature,
            code_paths=['preprocessing/'], 
            input_example=X.iloc[:5],
            registered_model_name=f"{CONFIG['params']['model']['model_name']}",  # ← crea versión en registry
        )
    
    model_uri = model_info.model_uri
    model_name = CONFIG['params']['model']['model_name']

    context.log.info(f"Modelo registrado: {model_name} v{model_info.registered_model_version}")

    context.log.info(f"Model URI: {model_uri}")
    context.log.info(f"Model Version:      {model_info.registered_model_version}")
    context.log.info(f"Run id:             {mlflow_run_id}")
    context.log.info(f"Model recall:          {hp_optimization_study.best_value}")

    return {
        "model_name": model_name,
        "version": model_info.registered_model_version,
        "run_id": mlflow_run_id,
        "model_uri" : model_uri
    }


@asset(io_manager_key="mem_io_manager")
def evaluate_model(context: AssetExecutionContext , train_model: dict, mlflow_run_id: str, mlflow_resource: MLflowResource, split_data: dict) -> dict:
    """Entrena el modelo con los mejores hiperparámetros encontrados por Optuna"""

    model_uri = train_model["model_uri"]
    mlflow.set_tracking_uri(mlflow_resource.tracking_uri)

    with mlflow.start_run(run_id=mlflow_run_id):

        model = mlflow.pyfunc.load_model(model_uri)
        X_test = split_data["X_test"]
        y_test = split_data["y_test"]

        preds = model.predict(X_test)
        recall = recall_score(y_test, preds)

        mlflow.log_metric("Recall", float(recall))
        context.log.info(f"Recall: {recall}")

    return {
        "recall" : recall
    }

@asset(io_manager_key="mem_io_manager")
def promote_model(context: AssetExecutionContext ,evaluate_model: dict, train_model: dict) -> str:

    """ 
        Selecciona automaticamente el mejor modelo por AUC-ROC
        y lo promueve a Produccion en MLFlow Model Registry
    """ 

    #train_info
    current_version = train_model["version"]
    model_name = train_model["model_name"]

    client = MlflowClient()
    champion = CONFIG['params']['model']['alias']['champ']
    challenger = CONFIG['params']['model']['alias']['chall']

    # obtengo todas las versiones registradas
    versions = client.search_model_versions(f"name='{model_name}'")

    # SI ES EL PRIMER MODELO (Caso v1)
    if len(versions) <= 1:
        client.set_registered_model_alias(model_name, champion, current_version)
        context.log.info(f"¡Primer modelo! v{current_version} asignado como Champion.")
        return f"{model_name}@{champion}"

    # Caso 1: si solo hay una version, le aplico el alias 'Champion', ya que solo hay un modelo registrado
    # if len(versions) == 1:

    #     client.set_registered_model_alias(
    #         name = model_name,
    #         alias = champion,
    #         version = versions[0].version
    #     )

    #     context.log.info(f"Primer modelo - v{versions[0].version} asignado como Champion")
    #     return f"{model_name}@Champion"
    
    # Caso 2: ya hay modelos, y el nuevo entra como Challenger
    latest_version = max(versions, key=lambda v: int(v.version))

    client.set_registered_model_alias(
        name = model_name,
        alias = challenger,
        version = latest_version.version
    )

    context.log.info(f"v{latest_version.version} asignado como Challenger")

    # comparo si este es mejor que el Champion ya registrado
    # obtengo datos del Champion
    champion_version = client.get_model_version_by_alias(
        name = model_name,
        alias = champion
    )
    champion_run = client.get_run(champion_version.run_id)
    champion_recall = champion_run.data.metrics.get("best_recall", -1)

    challenger_recall = evaluate_model["recall"]

    context.log.info(f"Champion recall:       {champion_recall:.4f}")
    context.log.info(f"Challenger recall:     {challenger_recall:.4f}")

    # Caso 3: el Challenger supera al modelo Champion --> lo destrona

    if challenger_recall > champion_recall :

        # asigno Challenger al modelo perdedor
        client.set_registered_model_alias(
            name = model_name,
            alias = challenger,
            version = champion_version.version
        )

        # asigno Champion al nuevo modelo
        client.set_registered_model_alias(
            name = model_name,
            alias = champion,
            version = latest_version.version
        )

        context.log.info(f"v{latest_version.version} asignado como Champion")

    else:

        context.log.info(f"v{champion_version.version} mantiene el Champion")

    return f"{model_name}@Champion"
