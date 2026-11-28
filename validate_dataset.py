"""Kiem tra file SEER truoc khi chay thi nghiem; khong huan luyen mo hinh."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "Breast_Cancer.csv"
REQUIRED = [
    "Age", "Race", "Marital Status", "T Stage", "N Stage", "6th Stage",
    "differentiate", "Grade", "A Stage", "Tumor Size", "Estrogen Status",
    "Progesterone Status", "Regional Node Examined", "Reginol Node Positive",
    "Survival Months", "Status"
]


def main():
    if not CSV.exists():
        print(f"FAIL: Khong tim thay {CSV}")
        print("Doc data/README_DATASET.txt de biet cach dat file.")
        return 2
    df = pd.read_csv(CSV)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        print("FAIL: Thieu cot:", ", ".join(missing))
        print("Cac cot hien co:", list(df.columns))
        return 2
    if len(df) != 4024:
        print(f"WARNING: Co {len(df)} dong; mo ta bo du lieu cong bo la 4024 dong.")
    nulls = df[REQUIRED].isna().sum()
    nulls = nulls[nulls > 0]
    statuses = sorted(df["Status"].astype(str).str.strip().unique().tolist())
    print("=== KIEM TRA DATASET ===")
    print("So dong:", len(df))
    print("So cot:", len(df.columns))
    print("Nhan Status:", statuses)
    print("Phan bo nhan:")
    print(df["Status"].astype(str).str.strip().value_counts(dropna=False).to_string())
    print("Ty le nhan (%):")
    print((100 * df["Status"].astype(str).str.strip().value_counts(normalize=True)).round(2).to_string())
    print("Gia tri thieu:", int(df[REQUIRED].isna().sum().sum()))
    if len(nulls):
        print(nulls.to_string())
    print("Survival Months: co trong CSV goc nhung KHONG duoc dung lam feature.")
    if set(statuses) != {"Alive", "Dead"}:
        print("FAIL: Status phai gom dung hai nhan Alive va Dead.")
        return 2
    if len(nulls):
        print("FAIL: Co gia tri thieu trong cac cot duoc yeu cau.")
        return 2
    print("PASS: Cau truc co ban phu hop. Tiep tuc chay demo.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
