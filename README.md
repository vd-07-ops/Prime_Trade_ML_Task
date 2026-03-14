# MLOps Signal Pipeline

A minimal, reproducible batch job that computes a rolling-mean binary trading signal on OHLCV close prices.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration
├── data.csv         # Input OHLCV dataset (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

No hard-coded paths — all file locations are supplied via CLI flags.

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml` at build time.
- Writes `metrics.json` and `run.log` inside the container.
- Prints the final metrics JSON to **stdout**.
- Exits with code **0** on success, non-zero on failure.

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility    |
| `window`  | int     | Rolling-mean window size (rows)          |
| `version` | string  | Pipeline version tag written to output   |

---

## Processing Logic

1. **Config validation** – checks required keys and types; sets `numpy.random.seed(seed)`.
2. **Data validation** – guards against missing file, invalid CSV, empty data, missing `close` column.
3. **Rolling mean** – `close.rolling(window=window, min_periods=window).mean()`.  
   The first `window - 1` rows have `NaN` rolling mean and are **excluded** from signal computation (warm-up period).
4. **Signal** – `signal = 1` if `close > rolling_mean`, else `0`.
5. **Metrics** – computed over valid (non-warm-up) rows only.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 25,
  "seed": 20,
  "status": "success"
}
```

> `rows_processed` is 9996 because `window=5` excludes the first 4 warm-up rows.

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

The metrics file is **always written**, even on failure.

---

## Reproducibility

All runs with the same `config.yaml` and `data.csv` produce identical outputs.  
The `seed` field in the config is applied via `numpy.random.seed()` before any computation.
