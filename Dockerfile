FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data.csv config.yaml run.py ./

CMD python run.py \
      --input data.csv \
      --config config.yaml \
      --output metrics.json \
      --log-file run.log \
    && echo "--- metrics.json ---" \
    && cat metrics.json
