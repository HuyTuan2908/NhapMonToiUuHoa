"""Phần bổ sung thực nghiệm cho đồ án RF-HPO (Chương 4 theo hướng dẫn: 4.4–4.10).
Đặt file này cùng thư mục với rf_hpo.py. Cần data/Breast_Cancer.csv (offline).

  # 4.4  Bảng test theo từng phương pháp — chọn nghiệm MỖI SEED bằng CV, chấm test, báo mean ± std
  python supplement_experiments.py summarize --trials results/full/trials.csv --out results/supplement

  # 4.7/4.8  Độ nhạy theo ngưỡng L (đổi ràng buộc trên trial đã lưu, không chạy lại, vài giây)
  python supplement_experiments.py threshold --dir results/full_scenario3 --out results/threshold_sensitivity

  # 4.8  Độ nhạy theo ngân sách B (chạy lại, lâu)
  python supplement_experiments.py budget --out results/budget_sensitivity

  # 4.9  Ablation: TPE có / không biết ràng buộc latency (cùng sampler, cùng ngân sách, 10 seed)
  python supplement_experiments.py ablation --n-range 5 300 --latency-ms 2 --out results/ablation

  # 4.6  Tổng quát hóa sang cách chia train/test khác (3 split × 5 seed)
  python supplement_experiments.py split --out results/split_generalization
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import demo
import rf_hpo as H

SPACE = dict(H.DEFAULT_SPACE)
METHODS = ("grid", "random", "tpe")


def write_rows(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        print("Không có dữ liệu để ghi:", path)
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("Đã lưu:", path)


def mean_std(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def get_space(args):
    s = dict(SPACE)
    if getattr(args, "n_range", None):
        s["n_estimators"] = tuple(args.n_range)
    return s


def run_methods(data, methods, n_seeds, budget, latency_ms, space, tag=""):
    trials = []
    for m in methods:
        for seed in ([0] if m == "grid" else range(n_seeds)):
            print(f"{tag}{demo.LABELS[m]} | seed={seed}")
            trials += H.run_search(m, data, budget, latency_ms, space, seed=seed, verbose=False)
    return trials


def best_per_seed(trials, latency_ms, space):
    """{(method, seed): best feasible trial hoặc None} — chọn bằng CV, không nhìn test."""
    groups = defaultdict(list)
    for t in trials:
        groups[(t["method"], int(t["seed"]))].append(t)
    return {k: H.analyze(ts, latency_ms, space) for k, ts in sorted(groups.items())}


def load_saved(d):
    trials = H.read_csv(os.path.join(d, "trials.csv"))
    cfg_path = os.path.join(d, "config.json")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(d, "summary.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    space = {k: tuple(v) for k, v in cfg["space"].items()}
    H.set_objective(trials[0].get("metric") or "f1_macro")
    return trials, space, float(cfg["config"]["latency_ms"])


# ----------------------------------------------------------------------------
# 4.4 Bảng tổng hợp + test cho từng phương pháp
# ----------------------------------------------------------------------------
def summarize(args):
    trials = H.read_csv(args.trials)
    if not trials:
        raise ValueError("File trial rỗng hoặc không đọc được")
    H.set_objective(trials[0].get("metric") or "f1_macro")
    space = get_space(args)
    d = os.path.dirname(args.trials)
    cfgs = [os.path.join(d, f) for f in ("config.json", "summary.json") if os.path.exists(os.path.join(d, f))]
    if cfgs:  # mặc định lấy miền và L đúng như lúc chạy
        cfg = json.load(open(cfgs[0], encoding="utf-8"))
        if args.n_range is None:
            space = {k: tuple(v) for k, v in cfg["space"].items()}
        if args.latency_ms is None:
            args.latency_ms = float(cfg["config"]["latency_ms"])
    if args.latency_ms is None:
        args.latency_ms = 20.0
    print(f"summarize: L = {args.latency_ms:g} ms, miền = {space}")
    for t in trials:
        t["feasible"] = float(t["latency_ms"]) <= args.latency_ms
    reps = best_per_seed(trials, args.latency_ms, space)
    data = H.load_data(args.dataset)

    # Mỗi seed: nghiệm chọn bằng CV của CHÍNH seed đó -> fit lại trên train -> chấm test 1 lần.
    # KHÔNG gộp mọi seed rồi lấy max (đó là chọn "best run" -> thiên lệch chọn lọc, mục 11 hướng dẫn).
    per_seed = []
    cache = {}
    for (method, seed), rep in reps.items():
        b = rep.get("best")
        row = {"method": method, "seed": seed, "trials": rep["n_trials"], "feasible_rate": rep["feasible_rate"],
               "best_cv_score": b["score"] if b else None, "best_cv_std": b["score_std"] if b else None,
               "best_latency_ms": b["latency_ms"] if b else None}
        if b:
            params = {p: int(b[p]) for p in H.PARAMS}
            row.update(params)
            key = tuple(params.values())
            if key not in cache:
                cache[key] = H.final_test(params, data)
            row.update(cache[key])
        per_seed.append(row)
    write_rows(per_seed, os.path.join(args.out, "per_seed_summary_with_test.csv"))

    baseline = H.final_test(H.DEFAULT_RF, data)
    agg = [{"method": "baseline_default", "n_seeds": 1, "n_feasible_seeds": 1,
            "test_f1_mean": baseline["test_f1_macro"], "test_f1_std": 0.0,
            "test_acc_mean": baseline["test_accuracy"], "test_latency_mean_ms": baseline["test_latency_ms"],
            "model_size_kb_mean": baseline["model_size_kb"]}]
    for method in sorted({r["method"] for r in per_seed}, key=lambda m: list(demo.COLORS).index(m)):
        rows = [r for r in per_seed if r["method"] == method]
        valid = [r for r in rows if r["best_cv_score"] is not None]
        cv_m, cv_s = mean_std([r["best_cv_score"] for r in valid])
        f1_m, f1_s = mean_std([r["test_f1_macro"] for r in valid])
        acc_m, acc_s = mean_std([r["test_accuracy"] for r in valid])
        agg.append({"method": method, "n_seeds": len(rows), "n_feasible_seeds": len(valid),
                    "best_cv_mean": cv_m, "best_cv_std": cv_s, "test_f1_mean": f1_m, "test_f1_std": f1_s,
                    "test_acc_mean": acc_m, "test_acc_std": acc_s,
                    "best_latency_mean_ms": mean_std([r["best_latency_ms"] for r in valid])[0],
                    "test_latency_mean_ms": mean_std([r["test_latency_ms"] for r in valid])[0],
                    "model_size_kb_mean": mean_std([r["model_size_kb"] for r in valid])[0],
                    "feasible_trial_rate_mean": float(np.mean([r["feasible_rate"] for r in rows])),
                    "cv_minus_test_f1": (cv_m - f1_m) if valid else None})
    write_rows(agg, os.path.join(args.out, "method_aggregate_with_test.csv"))
    print("\n{:30s} {:>16s} {:>16s} {:>10s}".format("Phương pháp", "CV best mean±std", "Test F1 mean±std", "CV−Test"))
    for r in agg:
        cv = f"{r['best_cv_mean']:.4f}±{r['best_cv_std']:.4f}" if r.get("best_cv_mean") is not None else "—"
        te = f"{r['test_f1_mean']:.4f}±{r['test_f1_std']:.4f}" if r.get("test_f1_mean") is not None else "—"
        gap = f"{r['cv_minus_test_f1']:+.4f}" if r.get("cv_minus_test_f1") is not None else ""
        print(f"{demo.LABELS.get(r['method'], r['method']):30s} {cv:>16s} {te:>16s} {gap:>10s}")
    print("Lưu ý: nghiệm mỗi seed chọn bằng CV; test chỉ để báo cáo, không dùng để chọn hay xếp hạng phương pháp. "
          "CV−Test dương lớn = dấu hiệu thiên lệch chọn lọc (lấy max của nhiều phép đo có nhiễu).")


# ----------------------------------------------------------------------------
# 4.7/4.8 Độ nhạy theo ngưỡng L (constraint thay đổi / thiết bị chậm hơn)
# ----------------------------------------------------------------------------
def threshold(args):
    trials, space, L0 = load_saved(args.dir)
    Ls = sorted(set(args.l_values + [L0]))
    data = H.load_data(trials[0]["dataset"])
    base = H.evaluate(H.DEFAULT_RF, data, 1e9)
    rows = []
    for L in Ls:
        for t in trials:
            t["feasible"] = t["latency_ms"] <= L
        for (method, seed), rep in best_per_seed(trials, L, space).items():
            b = rep.get("best")
            rows.append({"L_ms": L, "method": method, "seed": seed, "feasible_rate": rep["feasible_rate"],
                         "best_cv_score": b["score"] if b else None, "best_latency_ms": b["latency_ms"] if b else None,
                         "best_n_estimators": b["n_estimators"] if b else None,
                         "latency_binding": rep.get("latency_binding"), "baseline_feasible": base["latency_ms"] <= L})
    write_rows(rows, os.path.join(args.out, "threshold_sensitivity.csv"))

    methods = [m for m in demo.COLORS if any(r["method"] == m for r in rows)]
    agg = []
    print(f"\nBaseline RF mặc định: {H.obj_label()}={base['score']:.4f}, latency={base['latency_ms']:.2f} ms")
    print(f"{'L (ms)':>7s} " + " ".join(f"{demo.LABELS[m][:14]:>22s}" for m in methods) + "   baseline")
    for L in Ls:
        cells = []
        for m in methods:
            rs = [r for r in rows if r["L_ms"] == L and r["method"] == m]
            mu, sd = mean_std([r["best_cv_score"] for r in rs])
            fail = sum(r["best_cv_score"] is None for r in rs)
            fr = float(np.mean([r["feasible_rate"] for r in rs]))
            agg.append({"L_ms": L, "method": m, "best_cv_mean": mu, "best_cv_std": sd,
                        "feasible_rate_mean": fr, "failed_seeds": fail, "n_seeds": len(rs)})
            cells.append(f"{mu:.4f}" + (f"±{sd:.3f}" if len(rs) > 1 else "      ") + f" ({100 * fr:3.0f}%)"
                         if mu is not None else f"{'không khả thi':>22s}")
        print(f"{L:7.2f} " + " ".join(f"{c:>22s}" for c in cells) +
              ("   ✓" if base["latency_ms"] <= L else "   ✗ vi phạm"))
    write_rows(agg, os.path.join(args.out, "threshold_sensitivity_aggregate.csv"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        A = [a for a in agg if a["method"] == m]
        x = [a["L_ms"] for a in A]
        ax[0].errorbar(x, [a["best_cv_mean"] if a["best_cv_mean"] is not None else np.nan for a in A],
                       yerr=[a["best_cv_std"] or 0 for a in A], color=demo.COLORS[m], marker=demo.MARKERS[m],
                       capsize=3, label=demo.LABELS[m])
        ax[1].plot(x, [100 * a["feasible_rate_mean"] for a in A], color=demo.COLORS[m], marker=demo.MARKERS[m],
                   label=demo.LABELS[m])
    ax[0].axhline(base["score"], color="black", ls=":", lw=1, label="RF mặc định (nếu khả thi)")
    ax[0].axvline(base["latency_ms"], color="black", ls=":", lw=0.8)
    ax[0].axvline(L0, color="#d9534f", ls="--", lw=1, label=f"L lúc chạy = {L0:g} ms")
    ax[1].axvline(L0, color="#d9534f", ls="--", lw=1)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("Ngưỡng latency L (ms/mẫu, log)"); a.grid(alpha=0.3)
    ax[0].set_ylabel(f"Best feasible {H.obj_label()} (TB qua seed)")
    ax[1].set_ylabel("% trial khả thi")
    ax[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Độ nhạy theo ngưỡng L — {args.dir}  (≈ đường cong ε-constraint; thiết bị chậm k lần ≈ L/k)",
                 fontsize=10)
    fig.tight_layout()
    path = os.path.join(args.out, "threshold_sensitivity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã lưu:", path)
    print("Lưu ý: chính xác với Grid/Random (quỹ đạo không phụ thuộc L). Với TPE chỉ là xấp xỉ: nếu chạy lại "
          "với L mới, TPE sẽ lấy mẫu khác. Muốn số chính xác cho TPE ở một L cụ thể -> chạy demo.py full với L đó.")


# ----------------------------------------------------------------------------
# 4.8 Độ nhạy theo ngân sách B
# ----------------------------------------------------------------------------
def budget(args):
    H.set_objective(args.metric)
    space = get_space(args)
    data = H.load_data(args.dataset)
    rows = []
    for B in args.budgets:
        for method in METHODS:
            seeds = [0] if method == "grid" else range(args.seeds)
            for seed in seeds:
                print(f"Budget={B} | {method} | seed={seed}")
                trials = H.run_search(method, data, B, args.latency_ms, space, seed=seed, verbose=False)
                rep = H.analyze(trials, args.latency_ms, space)
                best = rep.get("best")
                rows.append({
                    "budget_requested": B, "method": method, "seed": seed,
                    "evaluations_actual": len(trials), "feasible_rate": rep["feasible_rate"],
                    "best_cv_score": best["score"] if best else None,
                    "best_latency_ms": best["latency_ms"] if best else None,
                    "runtime_seconds": max(float(t["elapsed_seconds"]) for t in trials) if trials else 0,
                })
    write_rows(rows, os.path.join(args.out, "budget_sensitivity.csv"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in METHODS:
        means, stds = [], []
        for B in args.budgets:
            vals = [float(r["best_cv_score"]) for r in rows
                    if r["method"] == method and r["budget_requested"] == B and r["best_cv_score"] is not None]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        ax.errorbar(args.budgets, means, yerr=stds, marker=demo.MARKERS[method], capsize=3,
                    color=demo.COLORS[method], label=demo.LABELS[method])
    ax.set_xlabel("Evaluation budget B")
    ax.set_ylabel(f"Best feasible {H.obj_label()} (CV)")
    ax.set_title(f"Sensitivity theo ngân sách tìm kiếm (L={args.latency_ms:g} ms)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(args.out, "budget_sensitivity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã lưu:", path)


# ----------------------------------------------------------------------------
# 4.9 Ablation: vai trò của việc TPE "biết" ràng buộc
# ----------------------------------------------------------------------------
def ablation(args):
    """tpe        : TPE xếp hạng lịch sử theo rank_key (khả thi trước) / Optuna constraints.
       tpe_nocons : cùng TPE, cùng seed, nhưng chỉ nhìn score -> ràng buộc chỉ dùng khi chọn nghiệm cuối.
    Nếu tpe tốt hơn rõ rệt -> cơ chế xử lý ràng buộc là thành phần tạo ra lợi thế (không chỉ do TPE)."""
    H.set_objective(args.metric)
    space = get_space(args)
    data = H.load_data(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    trials = run_methods(data, ["random", "tpe", "tpe_nocons"], args.seeds, args.budget, args.latency_ms, space,
                         tag="[ablation] ")
    H.write_csv(trials, os.path.join(args.out, "trials.csv"))
    H.save_json({"config": {**vars(args), "func": None}, "space": space, "environment": H.environment(),
                 "total_seconds": time.perf_counter() - t0}, os.path.join(args.out, "config.json"))
    demo.report_dataset(trials, args.latency_ms, space, data, args.out, "ablation", test=False)


# ----------------------------------------------------------------------------
# 4.6 Tổng quát hóa: split train/test khác
# ----------------------------------------------------------------------------
def split(args):
    from scipy.stats import wilcoxon
    H.set_objective(args.metric)
    space = get_space(args)
    os.makedirs(args.out, exist_ok=True)
    rows, all_trials = [], []
    for ss in args.split_seeds:
        data = H.load_data(args.dataset, split_seed=ss)
        trials = run_methods(data, METHODS, args.seeds, args.budget, args.latency_ms, space, tag=f"[split={ss}] ")
        for t in trials:
            t["split_seed"] = ss
        all_trials += trials
        base_cv = H.evaluate(H.DEFAULT_RF, data, args.latency_ms)
        base_te = H.final_test(H.DEFAULT_RF, data)
        rows.append({"split_seed": ss, "method": "baseline_default", "seed": 0, "best_cv_score": base_cv["score"],
                     "best_latency_ms": base_cv["latency_ms"], "feasible": base_cv["feasible"],
                     "test_f1_macro": base_te["test_f1_macro"]})
        for (m, seed), rep in best_per_seed(trials, args.latency_ms, space).items():
            b = rep.get("best")
            te = H.final_test({p: b[p] for p in H.PARAMS}, data) if b else {}
            rows.append({"split_seed": ss, "method": m, "seed": seed, "feasible_rate": rep["feasible_rate"],
                         "best_cv_score": b["score"] if b else None, "best_latency_ms": b["latency_ms"] if b else None,
                         "test_f1_macro": te.get("test_f1_macro")})
    write_rows(rows, os.path.join(args.out, "split_generalization.csv"))
    with open(os.path.join(args.out, "trials.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split_seed"] + H.CSV_COLS, extrasaction="ignore")
        w.writeheader(); w.writerows(all_trials)
    H.save_json({"config": {**vars(args), "func": None}, "space": space, "environment": H.environment()},
                os.path.join(args.out, "config.json"))

    print(f"\n{'split':>6s} {'phương pháp':30s} {'CV best mean±std':>18s} {'Test F1 mean':>13s}")
    for ss in args.split_seeds:
        for m in ("baseline_default",) + METHODS:
            rs = [r for r in rows if r["split_seed"] == ss and r["method"] == m]
            cv_m, cv_s = mean_std([r["best_cv_score"] for r in rs])
            te_m, _ = mean_std([r["test_f1_macro"] for r in rs])
            print(f"{ss:6d} {demo.LABELS.get(m, 'RF mặc định'):30s} "
                  f"{(f'{cv_m:.4f}±{cv_s:.4f}' if cv_m is not None else '—'):>18s} "
                  f"{(f'{te_m:.4f}' if te_m is not None else '—'):>13s}"
                  + ("  (vi phạm L -> không dùng được)" if m == "baseline_default" and not rs[0]["feasible"] else ""))
        paired = {}
        for r in rows:
            if r["split_seed"] == ss and r["method"] in ("tpe", "random") and r["best_cv_score"] is not None:
                paired.setdefault(int(r["seed"]), {})[r["method"]] = float(r["best_cv_score"])
        common = sorted(k for k, v in paired.items() if "tpe" in v and "random" in v)
        if len(common) >= 5:
            a = np.array([paired[k]["tpe"] for k in common], dtype=float)
            b = np.array([paired[k]["random"] for k in common], dtype=float)
            p = 1.0 if np.allclose(a - b, 0) else float(
                wilcoxon(a, b, alternative="two-sided", method="auto").pvalue)
            print(f"{'':6s} -> TPE vs Random (CV), Wilcoxon ghép cặp: p = {p:.4f} (n={len(common)} cặp seed)")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = ["baseline_default"] + list(METHODS)
    w = 0.8 / len(labels)
    for i, m in enumerate(labels):
        mus, sds = [], []
        for ss in args.split_seeds:
            mu, sd = mean_std([r["best_cv_score"] for r in rows if r["split_seed"] == ss and r["method"] == m])
            mus.append(mu if mu is not None else np.nan); sds.append(sd or 0)
        ax.bar(np.arange(len(args.split_seeds)) + (i - (len(labels) - 1) / 2) * w, mus, w, yerr=sds, capsize=3,
               color=demo.COLORS.get(m, "#333333"), alpha=0.85, label=demo.LABELS.get(m, "RF mặc định"))
    ax.set_xticks(range(len(args.split_seeds)))
    ax.set_xticklabels([f"split_seed={s}" for s in args.split_seeds])
    ax.set_ylabel(f"Best feasible {H.obj_label()} (CV)")
    lo = np.nanmin([r["best_cv_score"] for r in rows if r["best_cv_score"] is not None])
    ax.set_ylim(lo - 0.02, None)
    ax.set_title(f"Tổng quát hóa qua cách chia dữ liệu (B={args.budget}, L={args.latency_ms:g} ms)")
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = os.path.join(args.out, "split_generalization.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã lưu:", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def run_common(sp, budget_default=12):
        sp.add_argument("--latency-ms", type=float, default=20.0)
        sp.add_argument("--n-range", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                        help="mặc định 50 300")
        sp.add_argument("--dataset", choices=list(H.DATASETS), default="seer")
        sp.add_argument("--metric", choices=list(H.METRICS), default="f1_macro")
        sp.add_argument("--budget", type=int, default=budget_default)

    s = sub.add_parser("summarize", help="Bảng tổng hợp + test theo từng seed / phương pháp từ trials đã lưu")
    s.add_argument("--trials", default="results/full/trials.csv")
    s.add_argument("--out", default="results/supplement")
    s.add_argument("--latency-ms", type=float, default=None, help="mặc định: lấy từ config.json cạnh trials.csv")
    s.add_argument("--n-range", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    s.add_argument("--dataset", choices=list(H.DATASETS), default="seer")
    s.set_defaults(func=summarize)

    t = sub.add_parser("threshold", help="Độ nhạy theo ngưỡng L trên trial đã lưu (không chạy lại tối ưu)")
    t.add_argument("--dir", default="results/full_scenario3")
    t.add_argument("--l-values", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3, 5, 8, 12, 20])
    t.add_argument("--out", default="results/threshold_sensitivity")
    t.set_defaults(func=threshold)

    b = sub.add_parser("budget", help="Chạy sensitivity theo evaluation budget")
    run_common(b)
    b.add_argument("--budgets", type=int, nargs="+", default=[8, 12, 18, 27])
    b.add_argument("--seeds", type=int, default=10)
    b.add_argument("--out", default="results/budget_sensitivity")
    b.set_defaults(func=budget)

    a = sub.add_parser("ablation", help="TPE có vs không có xử lý ràng buộc (kèm Random làm mốc)")
    run_common(a)
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--out", default="results/ablation")
    a.set_defaults(func=ablation)

    sp = sub.add_parser("split", help="Lặp thí nghiệm trên nhiều cách chia train/test")
    run_common(sp)
    sp.add_argument("--split-seeds", type=int, nargs="+", default=[42, 1, 2])
    sp.add_argument("--seeds", type=int, default=5)
    sp.add_argument("--out", default="results/split_generalization")
    sp.set_defaults(func=split)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
