"""
Extract world model training metrics from log file -> CSV for R plotting.
"""

import re
import pandas as pd
from pathlib import Path

LOG_FILES = [
    Path("train_world_model_v3_nophysics.log"),
    Path("train_world_model_v3.log"),
]
OUT_CSV = Path("results/world_model_training_metrics.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
epoch_re = re.compile("Epoch\\s+(\\d+):\\s+Train=([0-9.]+)")
val_re = re.compile(
    "Val:\\s+corr=([0-9.\\-]+),\\s+KO_resp=([0-9.\\-]+),\\s+mass_res=([0-9.\\-eE]+)"
)
test_re = re.compile("Test:\\s+corr=([0-9.\\-]+),\\s+KO_resp=([0-9.\\-]+)")
comp_re = re.compile("Composite=([0-9.\\-]+)")
lr_re = re.compile("LR=([0-9.\\-eE]+)")
phase_re = re.compile("\\[Phase\\s+(\\d+)\\]")
rows = []
for LOG_FILE in LOG_FILES:
    if not LOG_FILE.exists():
        continue
    print(f"Parsing {LOG_FILE}...")
    current = {}
    with LOG_FILE.open() as f:
        for line in f:
            line = line.strip()
            m_phase = phase_re.search(line)
            if m_phase and "epoch" in current:
                current["phase"] = int(m_phase.group(1))
            m_epoch = epoch_re.search(line)
            if m_epoch:
                if "epoch" in current and "val_corr" in current:
                    rows.append(current)
                current = {
                    "epoch": int(m_epoch.group(1)),
                    "train_loss": float(m_epoch.group(2)),
                    "log_file": str(LOG_FILE),
                }
                continue
            m_val = val_re.search(line)
            if m_val and "epoch" in current:
                current["val_corr"] = float(m_val.group(1))
                current["val_ko_resp"] = float(m_val.group(2))
                current["val_mass_res"] = float(m_val.group(3))
                continue
            m_test = test_re.search(line)
            if m_test and "epoch" in current:
                current["test_corr"] = float(m_test.group(1))
                current["test_ko_resp"] = float(m_test.group(2))
                continue
            m_comp = comp_re.search(line)
            if m_comp and "epoch" in current:
                current["composite"] = float(m_comp.group(1))
                continue
            m_lr = lr_re.search(line)
            if m_lr and "epoch" in current:
                current["lr"] = float(m_lr.group(1))
                continue
    if "epoch" in current and "val_corr" in current:
        rows.append(current)
if rows:
    df = pd.DataFrame(rows).sort_values(["log_file", "epoch"])
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} epochs to {OUT_CSV}")
    print(df.head(10))
else:
    print("No data found in logs!")
