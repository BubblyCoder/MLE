from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


default_args = {
    "owner": "airflow",
    "retries" : 0
}

with DAG(
    dag_id = "credit_model_pipeline",
    description = "Monthly scoring and monitoring of the production credit model",
    default_args = default_args,
    schedule = "0 0 1 * *",
    start_date = datetime(2024,4,1),
    end_date =  datetime(2024,12,1),
    catchup = True,
    max_active_runs =  2
) as dag:

    model_inference =  BashOperator(
        task_id = "model_inference",
        bash_command = "cd /app && python model_inference.py --snapshotdate {{ ds }}"

    )

    model_monitor = BashOperator(
        task_id="model_monitor",
        bash_command="cd /app && python model_monitor.py --snapshotdate {{ ds }}",
    )

model_inference >> model_monitor