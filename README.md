# Prescriptive DGA Detector

- AutoML (H2O) predicts DGA vs LEGIT.
- Explanations via SHAP-like contributions.
- GenAI (Gemini) returns a JSON playbook: summary, risk, prioritized actions.

## Setup using bash

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Put data at data/dga.csv with columns: domain,label

## Train

python 1_train_and_export.py
# creates model/DGA_Leader.zip + model/DGA_Leader.bin + model/columns.json

## Analyze

python 2_analyze_domain.py example.com
python 2_analyze_domain.py jqwkejzvpl-61ab.net
