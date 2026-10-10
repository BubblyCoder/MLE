from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="hello_dag",
    description="Check that Airflow can run tasks and see the project",
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,
    catchup=False,
) as dag:

    say_hello = BashOperator(
        task_id="say_hello",
        bash_command='echo "Hello from Airflow"',
    )

    check_project = BashOperator(
        task_id="check_project",
        bash_command="ls /app && ls /app/data",
    )

    check_spark = BashOperator(
        task_id="check_spark",
        bash_command='java -version && python -c "import pyspark; print(pyspark.__version__)"',
    )

    say_hello >> check_project >> check_spark
