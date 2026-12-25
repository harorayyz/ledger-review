"""Create fake journal entries with planted anomalies."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # same data every run
DATA = Path("data")
DATA.mkdir(exist_ok=True)

N = 2000
USERS = ["asha", "ben", "carla", "dev"]
APPROVERS = ["maria", "john"]
ACCOUNTS = {
    "6100 Rent": "Monthly rent",
    "6200 Utilities": "Utility bill",
    "6300 Office Supplies": "Office supplies purchase",
    "6400 Travel": "Staff travel expense",
    "6500 Professional Fees": "Consulting invoice",
}

# 1. Normal entries: weekdays, someone else approves
days = pd.bdate_range("2026-01-01", "2026-11-30")
rows = []
for i in range(N):
    account = str(rng.choice(list(ACCOUNTS)))
    rows.append({
        "entry_id": f"JE{i:05d}",
        "date": rng.choice(days),
        "user": str(rng.choice(USERS)),
        "approver": str(rng.choice(APPROVERS)),
        "account": account,
        "amount": round(float(rng.lognormal(7, 0.8)), 2),
        "description": f"{ACCOUNTS[account]} ref {rng.integers(1000, 9999)}",
    })
df = pd.DataFrame(rows)

# 2. Plant 100 anomalies
TYPES = ["weekend", "round_amount", "self_approved",
         "duplicate", "under_limit", "vague"]
picked = rng.choice(N, size=200, replace=False)
targets, sources = picked[:100], picked[100:]  # sources stay clean
labels = {}
for n, (i, src) in enumerate(zip(targets, sources)):
    kind = TYPES[n % len(TYPES)]
    if kind == "weekend":
        d = df.at[i, "date"]
        df.at[i, "date"] = d + pd.Timedelta(days=5 - d.day_of_week)  # Saturday
    elif kind == "round_amount":
        df.at[i, "amount"] = float(rng.choice([20000, 25000, 50000]))
    elif kind == "self_approved":
        df.at[i, "approver"] = df.at[i, "user"]
    elif kind == "duplicate":
        for col in ["date", "account", "amount", "description"]:
            df.at[i, col] = df.at[src, col]
        labels[df.at[src, "entry_id"]] = kind  # both halves of the pair
    elif kind == "under_limit":
        df.at[i, "amount"] = round(float(rng.uniform(9500, 9999)), 2)
    elif kind == "vague":
        df.at[i, "description"] = str(rng.choice(["adj", "misc", "fix", "as discussed"]))
    labels[df.at[i, "entry_id"]] = kind

# 3. Save. Labels go in a separate file so detectors can't see them.
df.to_csv(DATA / "entries.csv", index=False)
pd.DataFrame(labels.items(), columns=["entry_id", "anomaly_type"]).to_csv(
    DATA / "labels.csv", index=False)
print(f"{len(df)} entries, {len(labels)} labelled anomalies")