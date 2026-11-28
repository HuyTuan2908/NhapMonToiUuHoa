"""Kiem tra nhanh tinh day du/nhat quan cua ket qua thi nghiem chinh."""
from pathlib import Path
import csv, json, sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "full"
EXPECTED = {"grid": 1, "random": 10, "tpe": 10}
BUDGET = 18
REQUIRED_FILES = ["trials.csv", "config.json", "seer_report.txt", "seer_summary.csv",
                  "seer_convergence.png", "seer_tradeoff.png", "seer_search_space.png"]


def main():
    missing = [f for f in REQUIRED_FILES if not (RESULTS / f).is_file()]
    if missing:
        print("FAIL: Thieu file ket qua:", ", ".join(missing))
        print("Hay chay run_core_windows.bat sau khi dataset da PASS.")
        return 2
    with open(RESULTS / "trials.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("FAIL: trials.csv rong.")
        return 2
    counts = {}
    errors = []
    for method, expected_seeds in EXPECTED.items():
        subset = [r for r in rows if r.get("method") == method]
        seeds = sorted({int(r["seed"]) for r in subset})
        if len(seeds) != expected_seeds:
            errors.append(f"{method}: co {len(seeds)} seed, can {expected_seeds}")
        for seed in seeds:
            n = sum(1 for r in subset if int(r["seed"]) == seed)
            if n != BUDGET:
                errors.append(f"{method}, seed={seed}: {n} trial, can {BUDGET}")
        counts[method] = {"seeds": len(seeds), "trials": len(subset)}
    for i, r in enumerate(rows, 1):
        for k in ("score", "latency_ms", "accuracy_cv", "f1_macro", "balanced_accuracy"):
            try:
                v = float(r[k])
                if not (v == v and abs(v) != float("inf")):
                    errors.append(f"dong {i}: {k} khong huu han")
            except Exception:
                errors.append(f"dong {i}: thieu/loi gia tri {k}")
        if r.get("feasible") not in ("True", "False"):
            errors.append(f"dong {i}: feasible khong hop le")
        if r.get("metric") != "f1_macro":
            errors.append(f"dong {i}: metric phai la f1_macro")
        if "best_feasible_score_so_far" not in r:
            errors.append(f"dong {i}: thieu best_feasible_score_so_far (ten cot objective dung)")
    try:
        cfg = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
        if cfg.get("config", {}).get("budget") != BUDGET:
            errors.append("config.json khong ghi budget=18")
    except Exception as e:
        errors.append(f"Khong doc duoc config.json: {e}")
    print("=== KIEM TRA KET QUA THI NGHIEM ===")
    print("Tong so dong trials:", len(rows))
    print("Thong ke:", json.dumps(counts, ensure_ascii=False))
    if errors:
        print("FAIL:")
        for e in errors[:30]: print(" -", e)
        if len(errors) > 30: print(f" - ... con {len(errors)-30} loi")
        return 2
    summary_path = RESULTS / "seer_summary.csv"
    if summary_path.is_file():
        with open(summary_path, newline="", encoding="utf-8-sig") as f:
            summary_headers = next(csv.reader(f), [])
        if "score_mean" not in summary_headers:
            errors.append("seer_summary.csv phai dung cot score_mean (khong dung acc_mean)")
        if "acc_mean" in summary_headers:
            errors.append("seer_summary.csv con cot acc_mean de gay nham voi Accuracy")
    print("PASS: Du file chinh, du seed/trial, objective F1-macro va ten cot nhat quan.")
    print("Luu y: PASS chi xac nhan tinh day du/nhat quan co ban, khong thay the viec doc phan tich khoa hoc.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
