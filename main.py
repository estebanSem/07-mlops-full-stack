from src.launch_runs import get_dagster_client, get_runs, launch_run


def main():
    print("Hello from 07-mlflow-dvc-dagster-integration-estebansem!")


if __name__ == "__main__":
    client = get_dagster_client()
    runs = get_runs()

    launch_run(
        client=client,
        runs=runs
    )
