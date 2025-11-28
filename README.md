
Pipeline DVC: `prepare -> train -> evaluate`

## Estructura
- `src/prepare.py`: toma `data/raw/dataset.csv` y genera:
  - `data/processed/train.csv`
  - `data/processed/test.csv`
- `src/train.py`: entrena Logistic Regression con `params.yaml` y guarda:
  - `models/model.joblib`
- `src/evaluate.py`: calcula métricas y guarda:
  - `metrics/metrics.json`

## Dataset
Este repo incluye un dataset tabular pequeño en:
- `data/raw/dataset.csv`

## Ejecutar (manual)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/prepare.py
python src/train.py
python src/evaluate.py
cat metrics/metrics.json
