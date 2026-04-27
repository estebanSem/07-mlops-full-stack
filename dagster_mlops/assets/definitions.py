
from dagster import AssetSelection, Definitions, FilesystemIOManager, InMemoryIOManager, define_asset_job, load_assets_from_modules
from dagster_mlops.assets import ml_pipeline
from dagster_mlops.assets import data
from dagster_mlops.resources.mlflow import MLflowResource
from dagster_mlops.resources.dvc_io_manager import DVCPandasIOManager

all_assets = load_assets_from_modules([ml_pipeline, data])

full_pipeline_job = define_asset_job(
    'full_pipeline_job',
    selection=AssetSelection.all(),
)

defs = Definitions(
    assets=all_assets,
    resources={
        'mlflow_resource': MLflowResource(  # <-- Clave cambiada a 'mlflow_resource'
            tracking_uri='http://mlflow:5000',
            experiment='07-mlflow-dagster-dvc',
        ),
        'dvc_io': DVCPandasIOManager(),
        'mem_io_manager': FilesystemIOManager()
    },
    jobs=[full_pipeline_job]
)