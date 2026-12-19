"""Task 01 - Prepare customer history (synthetic practice data).
Run:  python prepare_customer_history.py
Needs: pandas, scikit-learn
"""
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CONTRACTS = ["Monthly", "Quarterly", "Annual"]
COLS = ["customer_id", "tenure_months", "monthly_charge", "tickets", "contract", "churn"]

def check_data(df):
    """Report problems. Nothing is filled or changed silently."""
    issues = []
    miss = df[COLS].isna().sum()
    for c, n in miss.items():
        if n:
            issues.append(f"MISSING: {c} has {n} missing value(s)")
    if (df["tenure_months"] < 0).any():
        issues.append("RULE: tenure_months must be >= 0")
    if (df["monthly_charge"] < 0).any():
        issues.append("RULE: monthly_charge must be >= 0")
    if (df["tickets"] < 0).any():
        issues.append(f"RULE: tickets must be >= 0 ({int((df['tickets'] < 0).sum())} row(s) violate)")
    if (~df["churn"].dropna().isin([0, 1])).any():
        issues.append("RULE: churn must be 0 or 1")
    if (~df["contract"].dropna().isin(CONTRACTS)).any():
        issues.append("RULE: contract must be Monthly, Quarterly or Annual")
    return issues

def encode_contract(train, test):
    """One-hot encode contract. Categories come from the fixed list
    (not from churn), so no target leakage. Monthly is the base level."""
    out = []
    for d in (train, test):
        d = d.copy()
        for c in CONTRACTS[1:]:
            d[f"contract_{c}"] = (d["contract"] == c).astype(int)
        out.append(d.drop(columns="contract"))
    return out

def run(path):
    df = pd.read_csv(path)
    issues = check_data(df)
    if issues:
        return "STOPPED", issues, None
    df.insert(0, "row_id", range(1, len(df) + 1))   # customer_id repeats, so add unique row_id
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["churn"])
    train, test = encode_contract(train, test)      # split FIRST, then encode
    return "OK", [], (train.sort_values("row_id"), test.sort_values("row_id"))

if __name__ == "__main__":
    status, issues, parts = run("practice-data.csv")
    print(status, issues)
    train, test = parts
    train.to_csv("train.csv", index=False)
    test.to_csv("test.csv", index=False)
    pd.concat([train.assign(split="train"), test.assign(split="test")]).sort_values("row_id") \
      .to_csv("clean-table.csv", index=False)
    print("train", train.shape, "test", test.shape)
    print("churn rate train", round(train.churn.mean(), 3), "test", round(test.churn.mean(), 3))

    # ---- validation tests ----
    # T02: empty value / T03: rule violation (copies of the original, 1 change each)
    base = pd.read_csv("practice-data.csv")
    m = base.copy(); m.loc[4, "tenure_months"] = None
    m.to_csv("test_inputs/test_missing.csv", index=False)
    v = base.copy(); v.loc[4, "tickets"] = -3
    v.to_csv("test_inputs/test_violation.csv", index=False)

    s1, i1, p1 = run("practice-data.csv")
    s2, i2, _ = run("test_inputs/test_missing.csv")
    s3, i3, _ = run("test_inputs/test_violation.csv")
    cols_ok = list(train.columns)
    tmpl = pd.read_csv("validation-template.csv", dtype=str)
    obs = [
        (f"status={s1}; train={train.shape[0]} rows, test={test.shape[0]} rows; no issues; columns={cols_ok}",
         "PASS" if s1 == "OK" and len(train) + len(test) == 160 else "FAIL",
         "console output + train.csv, test.csv, clean-table.csv"),
        (f"status={s2}; {i2}; no value was filled",
         "PASS" if s2 == "STOPPED" and any("MISSING" in x for x in i2) else "FAIL",
         "test_inputs/test_missing.csv (row 5 tenure_months blank)"),
        (f"status={s3}; {i3}",
         "PASS" if s3 == "STOPPED" and any("tickets" in x for x in i3) else "FAIL",
         "test_inputs/test_violation.csv (row 5 tickets = -3)"),
    ]
    exp = [
        "Status OK; 160 rows split 128 train / 32 test; contract becomes contract_Quarterly and contract_Annual; no issues",
        "Status STOPPED; 1 missing value reported in tenure_months; nothing filled silently",
        "Status STOPPED; rule flagged: tickets must be >= 0",
    ]
    for i, (o, pf, ev) in enumerate(obs):
        tmpl.loc[i, ["expected", "observed", "pass_fail", "evidence"]] = [exp[i], o, pf, ev]
    tmpl.to_csv("validation-results.csv", index=False)
    print(tmpl[["test_id", "pass_fail"]])
