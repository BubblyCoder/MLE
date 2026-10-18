from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator


FIRST_SCORING_MONTH = "2024-04-01" 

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
    max_active_runs =  1
) as dag:

        #  =====================================
        #  First decide is this the first month
        # ======================================
        is_first_month = BranchPythonOperator(
            task_id = "is_first_month",
            python_callable = lambda ds: "build_datamart" if ds == FIRST_SCORING_MONTH else "skip_training",
            op_kwargs={"ds": "{{ ds }}"}

        )

        # ==========================
        #  For First Month Builds
        # ==========================

        build_datamart =  BashOperator(
            task_id = "build_datamart",
            bash_command = "cd /app && python main.py"

        )

        train_model = BashOperator(
            task_id = "train_model",
            bash_command = "cd /app && python model_train.py"

        )

        skip_training =  EmptyOperator(task_id = "skip_training")

        #  ==============================
        #  Every month: score and monitor
        #  ==============================
        model_inference =  BashOperator(
            task_id = "model_inference",
            bash_command = "cd /app && python model_inference.py --snapshotdate {{ ds }}",
            trigger_rule="none_failed_min_one_success", # run after Either train_model OR skip_training
        )


        model_monitor = BashOperator(
            task_id="model_monitor",
            bash_command="cd /app && python model_monitor.py --snapshotdate {{ ds }}",
        )

is_first_month >> [build_datamart, skip_training]
build_datamart >> train_model
[train_model, skip_training] >> model_inference >> model_monitor