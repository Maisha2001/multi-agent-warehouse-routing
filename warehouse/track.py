"""Record the audited final benchmark in a local MLflow experiment."""
import argparse
from pathlib import Path

from .final import PROTOCOL, audit, checked_protocol
from .transfer import digest, groups, read


def record(store, report_path):
    import mlflow
    from mlflow.tracking import MlflowClient

    protocol = checked_protocol()
    report = read(report_path)
    audit(protocol, report["episodes"])
    if report["summary"] != groups(report["episodes"]) or report["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("Report does not match the frozen evaluation")
    store = Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(store.as_uri())
    mlflow.set_experiment("Warehouse routing")
    with mlflow.start_run(run_name="Final generalization") as run:
        mlflow.log_params({"protocol": protocol["protocol"], "scenarios": len(report["episodes"]) // 7,
                           "report_sha256": digest(report_path), "protocol_sha256": digest(PROTOCOL)})
        for row in report["summary"]:
            if row["group"] == "all":
                for metric in ("delivered", "completed", "deliveries_per_100_ticks",
                               "stalled_episodes", "rejected_moves"):
                    mlflow.log_metric(f"{row['controller']}.{metric}", row[metric])
        mlflow.log_artifact(str(PROTOCOL), "protocol")
        mlflow.log_artifact(str(report_path), "results")
        for seed, actor in protocol["actors"].items():
            mlflow.log_artifact(actor["path"], f"models/{seed}")
        run_id = run.info.run_id
    client = MlflowClient()
    if len(client.get_run(run_id).data.metrics) != 35:
        raise RuntimeError("Incomplete local tracking record")
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="Directory for the local MLflow store")
    parser.add_argument("--report", type=Path, default=Path("results/final-v1.json"))
    args = parser.parse_args()
    print(record(args.store, args.report))
