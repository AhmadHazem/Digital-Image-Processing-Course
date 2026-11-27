"""List every MLflow run in ./mlruns with its status and logged metrics. Run from the project root:
    python scripts/checks/list_mlflow_runs.py
"""
import os

import mlflow

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
mlflow.set_tracking_uri("file://" + os.path.join(PROJECT_ROOT, "mlruns"))
client = mlflow.MlflowClient()
for exp in client.search_experiments():
    for run in client.search_runs([exp.experiment_id], order_by=["start_time DESC"]):
        print(f"[{exp.name}] {run.info.run_name}  status={run.info.status}  params={len(run.data.params)}")
        for key, value in sorted(run.data.metrics.items()):
            points = len(client.get_metric_history(run.info.run_id, key))
            print(f"    {key:15s} last={value:.4f}  points={points}")
