# MLOps Batch Pipeline — Rolling-Mean Signal Generation

A minimal, production-ready MLOps batch pipeline that computes a rolling-mean crossover signal on synthetic OHLCV market data. The pipeline emphasises **reproducibility** (deterministic seed-based runs), **observability** (structured logs + machine-readable metrics), and **deployment readiness** (Dockerized single-command execution).

---

## Project Structure

```
.
├── run.py              # Main pipeline script
├── config.yaml         # Pipeline configuration (seed, window, version)
├── data.csv            # Synthetic OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container definition
├── README.md           # This file
├── metrics.json        # Sample output — pipeline metrics
└── run.log             # Sample output — structured log
```

---

## Local Run Instructions

### 1. Prerequisites

- Python 3.9+
- pip

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### 4. Inspect outputs

```bash
cat metrics.json
cat run.log
```

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container runs the full pipeline and prints `metrics.json` to stdout on success. Exit code is **0** on success, **non-zero** on failure.

---

## Example metrics.json Output

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.492,
  "latency_ms": 10,
  "seed": 42,
  "status": "success"
}
```

> `latency_ms` varies by hardware; all other fields are deterministic.

---

## Reproducibility Notes

- **Deterministic seed**: `numpy.random.seed(42)` is called before any computation, ensuring identical outputs across runs.
- **Config-driven**: All parameters (seed, rolling window, version tag) live in `config.yaml` — no magic numbers in code.
- **Pinned dependencies**: `requirements.txt` specifies minimum library versions for reproducible builds.
- Running the pipeline multiple times with the same `data.csv` and `config.yaml` will always produce the same `signal_rate` and `rows_processed`.
