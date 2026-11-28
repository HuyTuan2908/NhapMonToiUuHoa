"""
demo.py — Demo tối ưu siêu tham số Random Forest (F1-macro vs Latency) trên SEER Breast Cancer (Kaggle).
Cần file data/Breast_Cancer.csv (tải một lần từ Kaggle: reihanenamdari/breast-cancer).

Ví dụ:
  # KB1) Cấu hình như báo cáo (~1,5 phút): 3 phương pháp, B=12, n∈[50,300], L=20 ms
  python demo.py run --out results/scenario1

  # KB2) Siết ràng buộc latency
  python demo.py run --latency-ms 5 --out results/scenario2

  # KB3) Siết mạnh + mở rộng miền (n≥50 gần như không còn khả thi khi L=2 ms)
  python demo.py run --n-range 5 300 --latency-ms 2 --out results/scenario3

  # Scalability (~30 giây)
  python demo.py scale

  # Thí nghiệm đầy đủ (B=18 cho mọi phương pháp, 10 seed), lưu sẵn để trình chiếu offline
  python demo.py full
  python demo.py full --n-range 5 300 --latency-ms 2 --budget 12 --out results/full_scenario3

  # Không chạy gì, chỉ mở lại kết quả đã lưu (phương án dự phòng)
  python demo.py show --dir results/full
"""
import argparse
import contextlib
import io
import os
import sys
import time
from collections import defaultdict

import matplotlib
if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")  # chạy script: chỉ lưu PNG; trong notebook vẫn hiện hình inline
import matplotlib.pyplot as plt
import numpy as np

import rf_hpo as H

COLORS = {"grid": "#7a7a7a", "random": "#e8a33d", "tpe": "#2a6fdb", "tpe_nocons": "#9b59b6"}
LABELS = {"grid": "Grid Search", "random": "Random Search", "tpe": "TPE (Bayesian)",
          "tpe_nocons": "TPE không ràng buộc (ablation)"}
MARKERS = {"grid": "s", "random": "^", "tpe": "o", "tpe_nocons": "D"}
SEP = "=" * 128  # dashboard tách phần kiểm định thống kê theo dòng này


# ----------------------------------------------------------------------------
# Biểu đồ
# ----------------------------------------------------------------------------
def plot_convergence(trials, path, title):
    by = defaultdict(lambda: defaultdict(list))
    for t in trials:
        by[t["method"]][t["seed"]].append(t)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, seeds in by.items():
        curves = []
        for ts in seeds.values():
            ts = sorted(ts, key=lambda t: t["trial"])
            curves.append([t["best_feasible_score_so_far"] for t in ts])
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves], dtype=float)
        x = np.arange(1, n + 1)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            mean = np.nanmean(arr, axis=0)
        ax.plot(x, mean, color=COLORS[m], marker=MARKERS[m], ms=4, lw=2,
                label=LABELS[m] + (f" (TB {len(curves)} seed)" if len(curves) > 1 else ""))
        if len(curves) > 1:
            with __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore")
                ax.fill_between(x, np.nanmin(arr, 0), np.nanmax(arr, 0), color=COLORS[m], alpha=0.15)
    ax.set_xlabel("Số lần đánh giá (trial)")
    ax.set_ylabel(f"{H.obj_label()} tốt nhất (khả thi) đến hiện tại")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    return fig


def plot_tradeoff(trials, latency_ms, best, path, title):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    xmax = max(max(t["latency_ms"] for t in trials) * 1.08, latency_ms * 1.15)
    ax.axvspan(latency_ms, xmax, color="#d9534f", alpha=0.07, label="Vùng vi phạm latency")
    ax.axvline(latency_ms, color="#d9534f", ls="--", lw=1.5)
    for m in COLORS:
        ts = [t for t in trials if t["method"] == m]
        if not ts:
            continue
        f = [t for t in ts if t["feasible"]]
        nf = [t for t in ts if not t["feasible"]]
        ax.scatter([t["latency_ms"] for t in f], [t["score"] for t in f], c=COLORS[m],
                   marker=MARKERS[m], s=36, alpha=0.8, label=LABELS[m])
        ax.scatter([t["latency_ms"] for t in nf], [t["score"] for t in nf], facecolors="none",
                   edgecolors=COLORS[m], marker=MARKERS[m], s=36, alpha=0.8)
    front = H.pareto_front(trials)
    ax.step([t["latency_ms"] for t in front], [t["score"] for t in front], where="post",
            color="black", lw=1.2, alpha=0.7, label="Biên Pareto (trade-off)")
    if best:
        ax.scatter([best["latency_ms"]], [best["score"]], marker="*", s=320, c="#2ca02c",
                   edgecolors="black", zorder=5, label="Nghiệm được chọn")
    ax.set_xlim(0, xmax)
    ax.text(latency_ms, ax.get_ylim()[0], f" L = {latency_ms:g} ms", color="#d9534f", va="bottom", fontsize=9)
    ax.set_xlabel("Latency (ms/mẫu, batch=1)")
    ax.set_ylabel(f"{H.obj_label()} (5-fold)")
    ax.set_title(title + "\n(điểm rỗng = vi phạm ràng buộc)", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_coverage(trials, space, path, title):
    methods = [m for m in COLORS if any(t["method"] == m for t in trials)]
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    accs = [t["score"] for t in trials]
    vmin, vmax = min(accs), max(accs)
    for ax, m in zip(axes, methods):
        ts = [t for t in trials if t["method"] == m]
        sc = ax.scatter([t["n_estimators"] for t in ts], [t["max_depth"] for t in ts],
                        c=[t["score"] for t in ts], cmap="viridis", vmin=vmin, vmax=vmax,
                        s=[20 + 2 * t["min_samples_split"] for t in ts],
                        edgecolors=["black" if t["feasible"] else "red" for t in ts], linewidths=0.6)
        ax.set_title(LABELS[m], fontsize=10)
        ax.set_xlabel("n_estimators")
        ax.set_xlim(space["n_estimators"][0] - 10, space["n_estimators"][1] + 10)
        ax.set_ylim(space["max_depth"][0] - 1, space["max_depth"][1] + 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("max_depth")
    fig.colorbar(sc, ax=axes.tolist(), label=H.obj_label(), shrink=0.85)
    fig.suptitle(title + "  (kích thước ~ min_samples_split, viền đỏ = vi phạm)", fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_boxplot(trials, latency_ms, space, path, title):
    """Phân phối qua các seed (yêu cầu mục 11 hướng dẫn: boxplot thay vì chỉ một con số).
    Trái: Score tốt nhất (khả thi) mỗi seed. Phải: % trial khả thi mỗi seed. Grid tất định -> 1 điểm."""
    groups = defaultdict(list)
    for t in trials:
        groups[(t["method"], t["seed"])].append(t)
    best, feas = defaultdict(list), defaultdict(list)
    for (m, _), ts in groups.items():
        rep = H.analyze(ts, latency_ms, space)
        feas[m].append(100 * rep["feasible_rate"])
        if rep["best"]:
            best[m].append(rep["best"]["score"])
    methods = [m for m in COLORS if m in feas]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, vals, ylab in [(axes[0], best, f"{H.obj_label()} tốt nhất (khả thi)"), (axes[1], feas, "% trial khả thi")]:
        data = [vals.get(m, []) for m in methods]
        pos = [i for i, d in enumerate(data, 1) if len(d) > 1]
        if pos:
            bp = ax.boxplot([data[i - 1] for i in pos], positions=pos, widths=0.5, patch_artist=True, showmeans=True,
                            showfliers=False, meanprops=dict(marker="^", markerfacecolor="#2ca02c", markeredgecolor="black"))
            for patch, i in zip(bp["boxes"], pos):
                patch.set_facecolor(COLORS[methods[i - 1]]); patch.set_alpha(0.35)
        rng = np.random.default_rng(0)
        for i, (m, d) in enumerate(zip(methods, data), 1):  # vẽ từng seed để thấy rõ n nhỏ
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(d)), d, color=COLORS[m], marker=MARKERS[m], s=22, zorder=3)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels([f"{LABELS[m]}\n(n={len(vals.get(m, []))})" for m in methods], fontsize=8)
        ax.set_ylabel(ylab); ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title + "  (mỗi điểm = 1 seed; ▲ xanh lá = mean; seed không có nghiệm khả thi không được vẽ ở hình trái)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# Báo cáo
# ----------------------------------------------------------------------------
def _iqr(v):
    return float(np.percentile(v, 75) - np.percentile(v, 25)) if len(v) else float("nan")


def summary_table(trials, latency_ms, space, data=None):
    rows = []
    groups = defaultdict(list)
    for t in trials:
        groups[(t["method"], t["seed"])].append(t)
    per_method = defaultdict(list)
    for (m, seed), ts in groups.items():
        rep = H.analyze(ts, latency_ms, space)
        b = rep["best"]
        first_hit = None
        if b:
            target = b["score"] - 1e-12
            first_hit = next(t["trial"] for t in sorted(ts, key=lambda t: t["trial"]) if t["feasible"]
                             and t["score"] >= target)
        per_method[m].append({"seed": seed, "rep": rep, "first_hit": first_hit, "trials": ts,
                              "runtime": max(t["elapsed_seconds"] for t in ts)})

    # Ngưỡng hội tụ chung cho mọi phương pháp (mục 10: "evaluations to threshold"):
    # = Score mà Grid đạt sau toàn bộ ngân sách; nếu không có Grid thì dùng trung vị best của mọi seed.
    grid_best = [r["rep"]["best"]["score"] for r in per_method.get("grid", []) if r["rep"]["best"]]
    all_best = [r["rep"]["best"]["score"] for R in per_method.values() for r in R if r["rep"]["best"]]
    thr = max(grid_best) if grid_best else (float(np.median(all_best)) if all_best else None)
    for R in per_method.values():
        for r in R:
            r["evals_to_thr"] = None
            if thr is not None:
                r["evals_to_thr"] = next((t["trial"] for t in sorted(r["trials"], key=lambda t: t["trial"])
                                          if t["feasible"] and t["score"] >= thr - 1e-12), None)

    W = len(SEP)
    print("\n" + SEP)
    print(f"{'Phương pháp':30s} {'#seed':>5s} {'Score mean±std':>15s} {'median [IQR]':>16s} {'Latency':>9s} "
          f"{'%khả thi':>9s} {'trial best':>10s} {'eval→ngưỡng':>13s} {'runtime(s)':>10s}")
    print("-" * W)
    for m in [k for k in COLORS if k in per_method]:
        R = per_method[m]
        accs = [r["rep"]["best"]["score"] for r in R if r["rep"]["best"]]
        lats = [r["rep"]["best"]["latency_ms"] for r in R if r["rep"]["best"]]
        fr = [r["rep"]["feasible_rate"] for r in R]
        hits = [r["first_hit"] for r in R if r["first_hit"]]
        reach = [r["evals_to_thr"] for r in R if r["evals_to_thr"]]
        rt = [r["runtime"] for r in R]
        b0 = R[0]["rep"]["best"]
        sd = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        acc_s = f"{np.mean(accs):.4f}±{sd:.4f}" if accs else "—"
        med_s = f"{np.median(accs):.4f} [{_iqr(accs):.4f}]" if accs else "—"
        reach_s = f"{np.mean(reach):.1f} ({len(reach)}/{len(R)})" if reach else f"— (0/{len(R)})"
        print(f"{LABELS[m]:30s} {len(R):5d} {acc_s:>15s} {med_s:>16s} {np.mean(lats) if lats else float('nan'):7.2f}ms"
              f"{100 * np.mean(fr):8.0f}% {np.mean(hits) if hits else float('nan'):10.1f} {reach_s:>13s} {np.mean(rt):10.1f}")
        rows.append({"method": m, "seeds": len(R), "n_feasible_seeds": len(accs),
                     "score_mean": float(np.mean(accs)) if accs else None,
                     "score_std": sd if accs else None,
                     "score_median": float(np.median(accs)) if accs else None,
                     "score_iqr": _iqr(accs) if accs else None,
                     "score_min": float(np.min(accs)) if accs else None,
                     "score_max": float(np.max(accs)) if accs else None,
                     "latency_mean": float(np.mean(lats)) if lats else None,
                     "feasible_rate": float(np.mean(fr)), "first_hit_mean": float(np.mean(hits)) if hits else None,
                     "evals_to_threshold_mean": float(np.mean(reach)) if reach else None,
                     "reach_threshold_rate": len(reach) / len(R),
                     "runtime_mean": float(np.mean(rt)), "best_seed0": b0})
    print(SEP)
    if thr is not None:
        print(f"Ngưỡng hội tụ = {thr:.4f} ({'Score Grid đạt sau cả ngân sách' if grid_best else 'trung vị best các seed'}); "
              "'eval→ngưỡng' = số evaluation trung bình để lần đầu đạt ngưỡng (số seed đạt / tổng seed). "
              "std dùng ddof=1 (độ lệch chuẩn mẫu).")
    stats_test(per_method)
    return rows


def stats_test(per_method):
    """Wilcoxon signed-rank ghép cặp theo seed; chỉ so sánh các seed có mặt ở cả hai nhóm."""
    from scipy.stats import wilcoxon

    pairs = [(a, b) for a, b in [("tpe", "random"), ("tpe", "tpe_nocons")]
             if len(per_method.get(a, [])) >= 5 and len(per_method.get(b, [])) >= 5]
    for ma, mb in pairs:
        print(f"Kiểm định Wilcoxon signed-rank ghép cặp theo seed, {LABELS[ma]} vs {LABELS[mb]}:")
        maps = {}
        for method in (ma, mb):
            maps[method] = {int(r["seed"]): r for r in per_method[method]}
        common = sorted(set(maps[ma]) & set(maps[mb]))
        print(f"  Số cặp seed chung: {len(common)}")
        metrics = [
            ("Score tốt nhất", lambda r: r["rep"]["best"]["score"] if r["rep"]["best"] else None),
            ("% trial khả thi", lambda r: r["rep"]["feasible_rate"]),
            ("trial đạt best", lambda r: r["first_hit"]),
        ]
        for name, getter in metrics:
            paired = [(getter(maps[ma][seed]), getter(maps[mb][seed])) for seed in common]
            paired = [(x, y) for x, y in paired if x is not None and y is not None
                      and np.isfinite(x) and np.isfinite(y)]
            if len(paired) < 5:
                print(f"  {name:16s}: không đủ cặp hợp lệ ({len(paired)})")
                continue
            a = np.array([x for x, _ in paired], dtype=float)
            b = np.array([y for _, y in paired], dtype=float)
            diff = a - b
            if np.allclose(diff, 0):
                p = 1.0
                stat = 0.0
            else:
                result = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox",
                                  correction=False, method="auto")
                p, stat = float(result.pvalue), float(result.statistic)
            print(f"  {name:16s}: {ma}={np.mean(a):.4f}, {mb}={np.mean(b):.4f}, "
                  f"median(diff)={np.median(diff):+.4f}, W={stat:.3f}, p={p:.4f} "
                  f"-> {'khác biệt CÓ ý nghĩa (p<0.05)' if p < 0.05 else 'CHƯA đủ bằng chứng khác biệt'}")
        print("  Lưu ý: kiểm định hai phía, ghép cặp theo seed; p-value là phân tích thăm dò, "
              "không chứng minh một phương pháp tốt hơn trên mọi dataset.")


class _Tee(io.TextIOBase):
    """Ghi đồng thời ra màn hình và file log."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st_ in self.streams:
            st_.write(s)
        return len(s)

    def flush(self):
        for st_ in self.streams:
            st_.flush()


def report_dataset(trials, latency_ms, space, data, out, tag, test=True):
    """In giải thích + vẽ hình cho một dataset. Toàn bộ phần in được lưu vào {tag}_report.txt,
    bảng tổng hợp vào {tag}_summary.csv -> mọi con số trong báo cáo truy được về file."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{tag}_report.txt"), "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        res = _report_dataset(trials, latency_ms, space, data, out, tag, test)
    rows = [{k: v for k, v in r.items() if k != "best_seed0"} for r in res["summary"]]
    H.write_rows(rows, os.path.join(out, f"{tag}_summary.csv"))
    print(f"Đã lưu log: {out}/{tag}_report.txt, bảng: {out}/{tag}_summary.csv")
    return res


def _report_dataset(trials, latency_ms, space, data, out, tag, test=True):
    rows = summary_table(trials, latency_ms, space)
    rep = H.analyze(trials, latency_ms, space)  # gộp mọi phương pháp: nghiệm tốt nhất toàn cục
    print("\n--- GIẢI THÍCH NGHIỆM (gộp tất cả phương pháp) ---")
    print(H.explain(rep, latency_ms, space))
    baseline = None
    if data is not None:
        baseline = H.evaluate(H.DEFAULT_RF, data, latency_ms)
        print("\n--- SO VỚI BASELINE KHÔNG TỐI ƯU: RandomForest mặc định (n=100, max_depth=None, s=2) ---")
        maj = max(np.mean(data.y_train), 1 - np.mean(data.y_train))
        print(f"(Tham chiếu: đoán toàn bộ là lớp đa số -> Accuracy = {maj:.4f}, F1-macro ≈ {maj / (1 + maj):.4f}, "
              "Balanced-Acc = 0.5000)")
        print(f"Baseline : Accuracy={baseline['accuracy_cv']:.4f}, F1-macro={baseline['f1_macro']:.4f}, "
              f"Balanced-Acc={baseline['balanced_accuracy']:.4f}")
        print(f"Baseline : {H.obj_label()}={baseline['score']:.4f} ± {baseline['score_std']:.4f}, "
              f"latency={baseline['latency_ms']:.2f} ms, {'khả thi' if baseline['feasible'] else 'VI PHẠM ràng buộc'}")
        if rep["best"]:
            b = rep["best"]
            print(f"Tối ưu   : {H.obj_label()}={b['score']:.4f} ± {b['score_std']:.4f}, latency={b['latency_ms']:.2f} ms")
            print(f"=> Chênh {H.OBJECTIVE} {b['score'] - baseline['score']:+.4f} "
                  f"(so với std CV ≈ {b['score_std']:.3f}); latency "
                  + (f"nhanh hơn x{baseline['latency_ms'] / b['latency_ms']:.1f}" if b["latency_ms"] <= baseline["latency_ms"]
                     else f"CHẬM hơn x{b['latency_ms'] / baseline['latency_ms']:.1f} (đổi tốc độ lấy chất lượng)")
                  + ("" if baseline["feasible"] else "; baseline KHÔNG dùng được vì vi phạm ngưỡng L"))
    final = None
    if test and rep["best"] and data is not None:
        final = H.final_test({p: rep["best"][p] for p in H.PARAMS}, data)
        print(f"\nĐánh giá trên TẬP TEST (chỉ 1 lần, sau khi đã chọn cấu hình): "
              f"accuracy={final['test_accuracy']:.4f}, F1-macro={final['test_f1_macro']:.4f}, "
              f"balanced-acc={final['test_balanced_accuracy']:.4f}, "
              f"latency={final['test_latency_ms']:.2f} ms/mẫu")
        bt = H.final_test(H.DEFAULT_RF, data)
        final["baseline_test"] = bt
        n_test = len(data.y_test)
        print(f"Baseline mặc định trên test: accuracy={bt['test_accuracy']:.4f}, F1-macro={bt['test_f1_macro']:.4f}, "
              f"balanced-acc={bt['test_balanced_accuracy']:.4f}, latency={bt['test_latency_ms']:.2f} ms/mẫu "
              f"(test có {n_test} mẫu -> 1 mẫu sai = {100 / n_test:.2f}% accuracy; chênh lệch "
              f"{abs(final['test_accuracy'] - bt['test_accuracy']) * n_test:.0f} mẫu)")
        print(f"Kích thước mô hình (triển khai): nghiệm {final['model_size_kb']:.0f} KB / {final['total_nodes']} nút "
              f"vs mặc định {bt['model_size_kb']:.0f} KB / {bt['total_nodes']} nút")
        print(f"Độ sâu thực tế lớn nhất của các cây: {final['actual_max_depth']} "
              f"(max_depth cho phép = {rep['best']['max_depth']})"
              + (" -> cận max_depth KHÔNG thực sự ràng buộc: cây tự dừng trước khi chạm giới hạn."
                 if final['actual_max_depth'] < rep['best']['max_depth'] else ""))
        vl = H.verify_latency({p: rep["best"][p] for p in H.PARAMS}, data, latency_ms)
        final["latency_check"] = vl
        print(f"Kiểm tra lại ràng buộc latency của nghiệm ({len(vl['latency_runs_ms'])} lần đo độc lập, mô hình fit trên "
              f"toàn bộ train): trung vị {vl['latency_median_ms']:.2f} ms, p90 {vl['latency_p90_ms']:.2f} ms, "
              f"max {vl['latency_max_ms']:.2f} ms; {100 * vl['feasible_share']:.0f}% số lần ≤ L = {latency_ms:g} ms"
              + (" -> khả thi ổn định." if vl["feasible_share"] == 1 else " -> KHÔNG ổn định, nghiệm nằm sát biên L.")
              + ("" if vl["safe_at_80pct_L"] else " p90 > 0.8·L: nên để biên an toàn khi triển khai."))
        if final["test_latency_ms"] > latency_ms:
            print(f"CẢNH BÁO: latency khi chạy thật ({final['test_latency_ms']:.2f} ms) > L. Nguyên nhân: mô hình fit "
                  "lại trên toàn bộ train (nhiều dữ liệu hơn -> cây lớn hơn) + nhiễu đo. Khi triển khai nên để "
                  "biên an toàn, ví dụ tối ưu với 0.8*L.")
    title = f"{tag} | L={latency_ms} ms"
    plot_convergence(trials, os.path.join(out, f"{tag}_convergence.png"), "Hội tụ — " + title)
    plot_tradeoff(trials, latency_ms, rep["best"], os.path.join(out, f"{tag}_tradeoff.png"), "Trade-off — " + title)
    plot_coverage(trials, space, os.path.join(out, f"{tag}_search_space.png"), "Vùng đã khám phá — " + title)
    extra = ""
    if len({(t["method"], t["seed"]) for t in trials}) > len({t["method"] for t in trials}):  # có nhiều seed
        plot_boxplot(trials, latency_ms, space, os.path.join(out, f"{tag}_boxplot.png"), "Phân phối qua seed — " + title)
        extra = ", _boxplot.png"
    print(f"\nĐã lưu hình: {out}/{tag}_convergence.png, _tradeoff.png, _search_space.png{extra}")
    return {"summary": rows, "analysis": {k: v for k, v in rep.items() if k != "near_best"},
            "baseline_default_rf": baseline, "final_test": final}


# ----------------------------------------------------------------------------
# Các lệnh
# ----------------------------------------------------------------------------
def default_metric(dataset):
    """SEER lệch lớp 85/15 -> F1-macro (Accuracy của 'đoán toàn bộ còn sống' đã là 0.847)."""
    return "f1_macro"


def get_space(a):
    return {"n_estimators": tuple(a.n_range), "max_depth": tuple(a.d_range), "min_samples_split": tuple(a.s_range)}


def cmd_run(a):
    space = get_space(a)
    data = H.load_data(a.dataset)
    print(f"Dataset: {a.dataset} | train={len(data.y_train)} test={len(data.y_test)} | B={a.budget} | "
          f"L={a.latency_ms} ms | miền: {space}")
    print("TPE dùng:", "Optuna" if H.HAS_OPTUNA else "MiniTPE (không có Optuna — chạy offline)")
    os.makedirs(a.out, exist_ok=True)
    all_trials = []
    for m in a.methods:
        print(f"\n>>> {LABELS[m]}")
        all_trials += H.run_search(m, data, a.budget, a.latency_ms, space, seed=a.seed)
    H.write_csv(all_trials, os.path.join(a.out, "trials.csv"))
    res = report_dataset(all_trials, a.latency_ms, space, data, a.out, a.dataset)
    H.save_json({"config": vars(a), "space": space, "environment": H.environment(), **res},
                os.path.join(a.out, "summary.json"))
    if a.show:
        plt.show()


def cmd_full(a):
    space = get_space(a)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "trials.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)
    t0 = time.perf_counter()
    for ds in a.datasets:
        H.set_objective(a.metric or default_metric(ds))
        data = H.load_data(ds)
        for m in ("grid", "random", "tpe"):
            for seed in ([0] if m == "grid" else range(a.seeds)):
                print(f"\n>>> {ds} | {LABELS[m]} | seed={seed}")
                ts = H.run_search(m, data, a.budget, a.latency_ms, space, seed=seed, verbose=False)
                H.write_csv(ts, csv_path, append=True)
                rep = H.analyze(ts, a.latency_ms, space)
                b = rep["best"]
                print(f"    best {H.OBJECTIVE}={b['score']:.4f} (n={b['n_estimators']}, d={b['max_depth']}, "
                      f"s={b['min_samples_split']}, lat={b['latency_ms']:.2f}ms)" if b else "    không có nghiệm khả thi")
    H.save_json({"config": vars(a), "space": space, "environment": H.environment(),
                 "total_seconds": time.perf_counter() - t0}, os.path.join(a.out, "config.json"))
    print(f"\nXong sau {time.perf_counter() - t0:.0f}s. Xem kết quả: python demo.py show --dir {a.out}")
    a.dir = a.out
    cmd_show(a)


def show_saved(dir="results/full", latency_ms=None, test=False):
    """Dùng trong notebook: mở lại kết quả đã lưu, có thể đổi ngưỡng L mà không chạy lại."""
    a = argparse.Namespace(dir=dir, latency_ms=latency_ms, latency_override=latency_ms is not None,
                           test=test, show=False)
    cmd_show(a)


def cmd_show(a):
    import json
    trials = H.read_csv(os.path.join(a.dir, "trials.csv"))
    H.set_objective(trials[0].get("metric") or "accuracy")
    cfg_path = os.path.join(a.dir, "config.json")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(a.dir, "summary.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    space = {k: tuple(v) for k, v in cfg["space"].items()}
    L = a.latency_ms if a.latency_override else cfg["config"]["latency_ms"]
    if a.latency_override:  # đánh giá lại tính khả thi theo ngưỡng mới, KHÔNG cần chạy lại
        for t in trials:
            t["feasible"] = t["latency_ms"] <= L
        recompute_best_so_far(trials, L)
    print(f"Kết quả đã lưu: {a.dir} | ngưỡng L={L} ms | môi trường: {cfg.get('environment')}")
    for ds in sorted(set(t["dataset"] for t in trials)):
        print(f"\n################ {ds} ################")
        data = H.load_data(ds)
        report_dataset([t for t in trials if t["dataset"] == ds], L, space, data, a.dir, ds + (f"_L{L:g}" if a.latency_override else ""),
                       test=a.test)
    if a.show:
        plt.show()


def cmd_scale(a):
    """Scalability: chi phí 1 evaluation theo số cây và theo kích thước tập train."""
    os.makedirs(a.out, exist_ok=True)
    full = H.load_data(a.dataset)
    print("A) Chi phí theo số cây (d=30, s=2, toàn bộ train)")
    print(f"{'n_estimators':>12s} {'eval (s)':>9s} {'latency (ms)':>13s} {'Score':>8s}")
    rows_n = []
    for n in a.n_values:
        r = H.evaluate({"n_estimators": n, "max_depth": 30, "min_samples_split": 2}, full, 1e9)
        rows_n.append(r)
        print(f"{n:12d} {r['eval_seconds']:9.2f} {r['latency_ms']:13.2f} {r['score']:8.4f}")
    print("\nB) Chi phí theo kích thước tập train (n=100, d=30, s=2)")
    print(f"{'% train':>8s} {'#mẫu':>6s} {'eval (s)':>9s} {'latency (ms)':>13s} {'Score':>8s}")
    rows_f = []
    for f in a.fractions:
        d = H.load_data(a.dataset, train_fraction=f)
        r = H.evaluate({"n_estimators": 100, "max_depth": 30, "min_samples_split": 2}, d, 1e9)
        r["n_train"] = len(d.y_train)
        rows_f.append(r)
        print(f"{100 * f:7.0f}% {r['n_train']:6d} {r['eval_seconds']:9.2f} {r['latency_ms']:13.2f} {r['score']:8.4f}")
    slope = np.polyfit([r["n_estimators"] for r in rows_n], [r["latency_ms"] for r in rows_n], 1)[0]
    t_max = rows_n[-1]["eval_seconds"]
    t_n = rows_n[-1]["eval_seconds"] / rows_n[0]["eval_seconds"]
    t_f = rows_f[-1]["eval_seconds"] / rows_f[0]["eval_seconds"]
    print(f"\nNhận xét (đo trên máy này):")
    print(f" - Số cây x{a.n_values[-1] / a.n_values[0]:.0f} -> thời gian 1 evaluation x{t_n:.1f}, latency tăng ~tuyến tính "
          f"≈ {slope:.3f} ms/cây. Số cây là yếu tố chi phối cả chi phí tìm kiếm lẫn latency.")
    print(f" - Dữ liệu train x{rows_f[-1]['n_train'] / rows_f[0]['n_train']:.0f} -> thời gian x{t_f:.1f}: với vài trăm mẫu, "
          "chi phí cố định (khởi tạo, song song hóa) chiếm phần lớn nên gần như không đổi. Lý thuyết fit RF ~ O(n·N·log N) "
          "cho thấy chi phí sẽ tăng rõ khi N lên hàng chục nghìn mẫu — đây là suy luận, chưa được đo trong đồ án.")
    print(f" - Tổng chi phí tìm kiếm ≈ B × K lượt fit: B=18, K=5, cấu hình lớn nhất ≈ {rows_n[-1]['eval_seconds']:.1f} s/evaluation "
          f"-> tối đa ≈ {18 * rows_n[-1]['eval_seconds']:.0f} s/lần tìm kiếm; chi phí tăng tuyến tính theo B.")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot([r["n_estimators"] for r in rows_n], [r["latency_ms"] for r in rows_n], "o-", color=COLORS["tpe"], label="latency (ms/mẫu)")
    ax2 = ax[0].twinx()
    ax2.plot([r["n_estimators"] for r in rows_n], [r["eval_seconds"] for r in rows_n], "s--", color=COLORS["random"], label="thời gian 1 evaluation (s)")
    ax[0].set_xlabel("n_estimators"); ax[0].set_ylabel("latency (ms/mẫu)"); ax2.set_ylabel("thời gian 1 evaluation (s)")
    ax[0].set_title("Theo số cây", fontsize=10); ax[0].grid(alpha=0.3)
    ax[0].legend(loc="upper left", frameon=False, fontsize=8); ax2.legend(loc="lower right", frameon=False, fontsize=8)
    ax[1].plot([r["n_train"] for r in rows_f], [r["eval_seconds"] for r in rows_f], "o-", color=COLORS["grid"])
    ax[1].set_xlabel("số mẫu train"); ax[1].set_ylabel("thời gian 1 evaluation (s)")
    ax[1].set_title("Theo kích thước dữ liệu (n=100)", fontsize=10); ax[1].grid(alpha=0.3)
    fig.suptitle(f"Scalability — {a.dataset}", fontsize=11)
    fig.savefig(os.path.join(a.out, "scalability.png"), dpi=140, bbox_inches="tight")
    H.write_csv(rows_n + rows_f, os.path.join(a.out, "scalability.csv"))
    print(f"Đã lưu: {a.out}/scalability.png, scalability.csv")
    if a.show:
        plt.show()


def recompute_best_so_far(trials, L):
    groups = defaultdict(list)
    for t in trials:
        groups[(t["dataset"], t["method"], t["seed"])].append(t)
    for ts in groups.values():
        best = float("nan")
        for t in sorted(ts, key=lambda t: t["trial"]):
            if t["feasible"] and not (t["score"] <= best):
                best = t["score"]
            t["best_feasible_score_so_far"] = best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--latency-ms", type=float, default=20.0, help="ngưỡng latency L (ms/mẫu)")
        sp.add_argument("--n-range", type=int, nargs=2, default=[50, 300], metavar=("LO", "HI"))
        sp.add_argument("--d-range", type=int, nargs=2, default=[3, 30], metavar=("LO", "HI"))
        sp.add_argument("--s-range", type=int, nargs=2, default=[2, 20], metavar=("LO", "HI"))
        sp.add_argument("--show", action="store_true", help="mở cửa sổ hình (mặc định chỉ lưu PNG)")
        sp.add_argument("--metric", choices=list(H.METRICS), default=None,
                        help="hàm mục tiêu: f1_macro (mặc định) | accuracy | balanced_accuracy")

    r = sub.add_parser("run", help="chạy nhanh trên một dataset")
    common(r)
    r.add_argument("--dataset", choices=list(H.DATASETS), default="seer")
    r.add_argument("--budget", type=int, default=12, help="ngân sách B (số cấu hình được đánh giá)")
    r.add_argument("--methods", nargs="+", choices=["grid", "random", "tpe", "tpe_nocons"], default=["grid", "random", "tpe"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="results/run")
    r.set_defaults(func=cmd_run)

    f = sub.add_parser("full", help="thí nghiệm đầy đủ: 2 dataset x 3 phương pháp x nhiều seed")
    common(f)
    f.add_argument("--budget", type=int, default=18, help="18 = lưới 3x3x2 -> mọi phương pháp dùng đúng cùng số evaluation")
    f.add_argument("--seeds", type=int, default=10)
    f.add_argument("--datasets", nargs="+", choices=list(H.DATASETS), default=["seer"])
    f.add_argument("--out", default="results/full")
    f.add_argument("--test", action="store_true", default=True)
    f.set_defaults(func=cmd_full)

    s = sub.add_parser("show", help="mở lại kết quả đã lưu, không chạy tối ưu")
    common(s)
    s.add_argument("--dir", default="results/full")
    s.add_argument("--test", action="store_true", help="fit lại nghiệm và chấm tập test (vài giây)")
    s.set_defaults(func=cmd_show)

    c = sub.add_parser("scale", help="phân tích scalability: chi phí theo số cây và kích thước dữ liệu")
    c.add_argument("--n-values", type=int, nargs="+", default=[10, 25, 50, 100, 200, 300])
    c.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    c.add_argument("--out", default="results/scalability")
    c.add_argument("--dataset", choices=list(H.DATASETS), default="seer")
    c.add_argument("--metric", choices=list(H.METRICS), default=None)
    c.add_argument("--show", action="store_true")
    c.set_defaults(func=cmd_scale)

    a = p.parse_args()
    a.latency_override = a.cmd == "show" and "--latency-ms" in sys.argv
    if a.cmd != "show":
        ds = getattr(a, "dataset", None) or (getattr(a, "datasets", None) or ["seer"])[0]
        H.set_objective(a.metric or default_metric(ds))
        print(f"Hàm mục tiêu: {H.obj_label()}")
    a.func(a)


if __name__ == "__main__":
    main()
