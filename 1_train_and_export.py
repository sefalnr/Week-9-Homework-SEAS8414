# 1_train_and_export.py
import os, json
import h2o # type: ignore
from h2o.automl import H2OAutoML # type: ignore
import pandas as pd
from utils_features import featurize_domain

DATA_CSV = os.environ.get("DGA_DATA", "data/dga.csv")  # needs columns: domain,label
MODEL_DIR = "model"
MOJO_PATH = os.path.join(MODEL_DIR, "DGA_Leader.zip")
BIN_PATH  = os.path.join(MODEL_DIR, "DGA_Leader.bin")
COLUMNS_PATH = os.path.join(MODEL_DIR, "columns.json")

def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        f = featurize_domain(r["domain"])
        f["label"] = r["label"]
        rows.append(f)
    return pd.concat(rows, ignore_index=True)

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    raw = pd.read_csv(DATA_CSV)
    assert {"domain","label"}.issubset(raw.columns), "CSV must have 'domain','label'"

    data = build_feature_table(raw)[["length","entropy","label"]]

    h2o.init(nthreads=-1, max_mem_size="4G")
    hf = h2o.H2OFrame(data)
    hf["label"] = hf["label"].asfactor()

    train, test = hf.split_frame(ratios=[0.8], seed=42)
    aml = H2OAutoML(max_runtime_secs=120, seed=42, balance_classes=True)
    aml.train(y="label", training_frame=train, leaderboard_frame=test)

    leader = aml.leader
    mojo_path = leader.download_mojo(path=MODEL_DIR, get_genmodel_jar=False)
    os.replace(mojo_path, MOJO_PATH)
    bin_path = h2o.save_model(model=leader, path=MODEL_DIR, force=True)
    os.replace(bin_path, BIN_PATH)

    with open(COLUMNS_PATH, "w") as f:
        json.dump({"features": ["length","entropy"]}, f, indent=2)

    print(f"Saved MOJO → {MOJO_PATH}")
    print(f"Saved H2O model → {BIN_PATH}")
    h2o.shutdown(prompt=False)

if __name__ == "__main__":
    main()
