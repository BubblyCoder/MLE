# Start from Airflow's official image, on Python 3.10
FROM apache/airflow:2.10.5-python3.10

# Switch to root so we can install system software
USER root
ENV DEBIAN_FRONTEND=noninteractive

# Install Java (Spark needs it), procps and bash
RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jdk-headless procps bash && \
    rm -rf /var/lib/apt/lists/* 

# Tell Spark where Java is
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH=$PATH:$JAVA_HOME/bin

WORKDIR /app
COPY requirements.txt ./

# Switch back to the normal airflow user before installing Python packages
USER airflow
RUN pip install --no-cache-dir -r requirements.txt


# Let any user in group 0 (e.g. your WSL user via AIRFLOW_UID) write to the installed packages' folders
RUN chmod -R g+rwX /home/airflow/.local
