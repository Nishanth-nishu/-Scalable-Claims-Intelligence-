# Multi-stage build for ML Pipeline
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for Spark and ML libraries
RUN apt-get update && apt-get install -y \
    default-jdk \
    build-essential \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Set Java Home for Spark
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

# Expose API port
EXPOSE 8001

# Default command: run the API (pipeline can be run separately)
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8001"]
