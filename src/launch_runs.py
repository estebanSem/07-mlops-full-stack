from pathlib            import Path
import time
from dagster            import DagsterRunStatus
from dagster_graphql    import DagsterGraphQLClient
from utils.parser         import YamlParser

YAML_FILE = Path(__file__).resolve().parent.parent / "runs.yaml"
yaml_parser = YamlParser()
CONFIG = yaml_parser.load_yaml(YAML_FILE)

def get_runs() -> list:

    runs = CONFIG['runs']

    return runs

def get_dagster_client() -> DagsterGraphQLClient:

    client = DagsterGraphQLClient("localhost", port_number=3000)

    return client

def launch_run(client: DagsterGraphQLClient, runs: list):
    """ Crea un experimento por cada RUN que hay definido en runs.yaml """

    launched = []

    for run in runs:

        run_name = run['run_name']
        run_config = run['config']

        print(f"Lanzando run: {run_name}")

        # crea la ejecucion de hp_optimization_study
        run_id = client.submit_job_execution(
            job_name="__ASSET_JOB",
            run_config=run_config,
            tags={"run_name":run_name}
        )

        launched.append({'run_name': run_name, 'run_id': run_id})
        print(f"  ✓ Encolado con run_id: {run_id}")

        # Espera a que termine antes de lanzar el siguiente
        status = wait_for_run(client, run_id)

        if status == DagsterRunStatus.SUCCESS:
            print(f"  ✓ {run_name} completado con éxito")
        elif status == DagsterRunStatus.FAILURE:
            print(f"  ✗ {run_name} ha fallado — abortando lanzamientos")
            break  # ← para si un run falla, no lanza los siguientes
        elif status == DagsterRunStatus.CANCELED:
            print(f"  ✗ {run_name} cancelado — abortando lanzamientos")
            break 

    print("\n--- Resumen de runs lanzados ---")
    for r in launched:
        print(f"  {r['run_name']} → {r['run_id']}")

    return launched

def wait_for_run(client: DagsterGraphQLClient, run_id: str, poll_interval: int = 10):
    """Espera a que un run termine antes de continuar."""

    # defino los 3 tipos de estados que tiene el run de Dagster
    terminal_statuses = {
        DagsterRunStatus.SUCCESS,
        DagsterRunStatus.FAILURE,
        DagsterRunStatus.CANCELED,
    }

    # mientras el estado no coincida con uno de los 3, no salgo del bucle.
    # compruebo cada 10 segundos
    while True:
        status = client.get_run_status(run_id)
        print(f"  Estado del run {run_id}: {status}")

        if status in terminal_statuses:
            return status

        time.sleep(poll_interval)

if __name__ == "__main__":

    client = get_dagster_client()
    runs = get_runs()

    launch_run(
        client=client,
        runs=runs
    )