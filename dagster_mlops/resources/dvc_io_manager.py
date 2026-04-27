# dvc_io_manager.py
import pandas as pd
from dagster import ConfigurableIOManager, OutputContext, InputContext
import os
import subprocess

class DVCPandasIOManager(ConfigurableIOManager):
    def _get_path(self, context: OutputContext):
        return os.path.join("data", f"{context.asset_key.to_user_string()}.csv")

    def handle_output(self, context: OutputContext, obj: pd.DataFrame):
        path = self._get_path(context)
        obj.to_csv(path, index=False)
        subprocess.run(["dvc", "add", path], check=True)
        # En un pipeline real, haríamos commit aquí
        # subprocess.run(["git", "add", f"{path}.dvc"], check=True)
        # subprocess.run(["git", "commit", "-m", f"Update {context.asset_key}"], check=True)

    def load_input(self, context: InputContext) -> pd.DataFrame:
        path = self._get_path(context.upstream_output)
        return pd.read_csv(path)
