python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=...     # or set in .env
mkdir -p data && printf "domain,label\nexample.com,LEGIT\nzqkplx9n-1ab2.biz,DGA\n" > data/dga.csv
python 1_train_and_export.py
python 2_analyze_domain.py example.com
python 2_analyze_domain.py zqkplx9n-1ab2.biz
