import os, sys, json
import h2o, pandas as pd # type: ignore
from h2o.mojomodel import H2OMojoModel # type: ignore
from genai_playbook import generate_prescriptive_plan
from utils_features import featurize_domain

MODEL_DIR = "model"
MOJO_PATH = os.path.join(MODEL_DIR, "DGA_Leader.zip")
BIN_PATH  = os.path.join(MODEL_DIR, "DGA_Leader.bin")
COLUMNS_PATH = os.path.join(MODEL_DIR, "columns.json")

def main():
    domain = sys.argv[1] if len(sys.argv) > 1 else input("Enter a domain: ").strip()
    feats = featurize_domain(domain)

    with open(COLUMNS_PATH) as f:
        order = json.load(f)["features"]
    feats = feats[order]

    # Start H2O for scoring+explanations
    h2o.init(nthreads=-1, max_mem_size="2G")

    # 1) Predict with MOJO
    mojo = H2OMojoModel(MOJO_PATH)
    hf = h2o.H2OFrame(feats)
    pred = mojo.predict(hf).as_data_frame()
    prob_cols = [c for c in pred.columns if c.startswith("p")]
    p_dga = float(pred[prob_cols[-1]][0]) if prob_cols else 0.5
    verdict = "DGA" if p_dga >= 0.5 else "LEGIT"

    # 2) Explain with contributions (requires full H2O model)
    model = h2o.load_model(BIN_PATH)
    contrib = model.predict_contributions(hf).as_data_frame()
    top = []
    for c in contrib.columns:
        if c.upper() == "BIAS": continue
        top.append({"feature": c, "value": float(contrib[c][0])})
    top = sorted(top, key=lambda x: abs(x["value"]), reverse=True)[:5]

    summary = {
        "domain": domain,
        "features": feats.to_dict(orient="records")[0],
        "prediction": verdict,
        "prob_dga": round(p_dga, 4),
        "top_contributors": top
    }

    # 3) Prescribe with GenAI 
    plan = generate_prescriptive_plan(summary)

    print("\n=== DECISION ===")
    print(json.dumps({"domain": domain, "prediction": verdict, "prob_dga": p_dga}, indent=2))
    print("\n=== EXPLANATION (Top contributors) ===")
    print(json.dumps(top, indent=2))
    print("\n=== PRESCRIPTIVE PLAN (GenAI) ===")
    print(json.dumps(plan, indent=2, ensure_ascii=False))

    h2o.shutdown(prompt=False)

if __name__ == "__main__":
    main()
