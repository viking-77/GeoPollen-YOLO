# Backend

Run from the project root after a selected-model manifest has been created:

```bash
source scripts/activate.sh
export POLLEN_MODEL_MANIFEST=artifacts/models/current.json
python backend/app.py
```

Place the existing frontend at `templates/index.html`, or set `POLLEN_TEMPLATE_DIR` to its directory. The existing routes and response fields are preserved. Breeding-line threshold decisions intentionally remain disabled until biological thresholds have been independently defined and validated.
