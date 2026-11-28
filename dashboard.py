"""
dashboard.py — Dashboard Streamlit cho demo tối ưu siêu tham số Random Forest (SEER Breast Cancer, Kaggle).

Chạy (offline, không cần Internet):
    pip install streamlit          # cài một lần ở nhà
    streamlit run dashboard.py     # mở http://localhost:8501 trên trình duyệt

Hai chế độ:
  • Chạy tối ưu (live): chỉnh miền tìm kiếm / ngưỡng latency / ngân sách → bấm Chạy.
  • Kết quả đã lưu: mở results/*/trials.csv (dự phòng khi không kịp chạy), có thể đổi ngưỡng L.
"""
import contextlib
import glob
import io
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import streamlit as st

import demo
import rf_hpo as H

st.set_page_config(page_title="RF HPO — Accuracy vs Latency", layout="wide")
TMP = tempfile.mkdtemp(prefix="rfhpo_")

PRESETS = {
    "KB1 — Cấu hình báo cáo (n∈[50,300], L=20 ms)": dict(n=(50, 300), L=20.0),
    "KB2 — Siết ràng buộc (n∈[50,300], L=5 ms)": dict(n=(50, 300), L=5.0),
    "KB3 — Siết mạnh + mở rộng miền (n∈[5,300], L=2 ms)": dict(n=(5, 300), L=2.0),
    "Tùy chỉnh": dict(n=(50, 300), L=20.0),
}


@st.cache_data(show_spinner=False)
def load_data(dataset):
    return H.load_data(dataset)


@st.cache_data(show_spinner="Đánh giá baseline RF mặc định...")
def baseline_eval(dataset, latency_ms, metric):
    H.set_objective(metric)
    data = load_data(dataset)
    return H.evaluate(H.DEFAULT_RF, data, latency_ms), H.final_test(H.DEFAULT_RF, data)


@st.cache_data(show_spinner="Fit lại nghiệm trên toàn bộ train, chấm test...")
def solution_check(dataset, params_items, L):
    """Cache theo (cấu hình, L): không fit lại mỗi lần người dùng bấm nút trên trang."""
    data, x = load_data(dataset), dict(params_items)
    return H.final_test(x, data), H.verify_latency(x, data, L)


def default_metric(dataset):
    return "f1_macro"


if not os.path.exists(H.SEER_CSV):
    st.error(f"Không thấy {H.SEER_CSV}. Tải 'Breast Cancer' (reihanenamdari) trên Kaggle và đặt "
             "Breast_Cancer.csv vào thư mục data/.")
    st.stop()


def to_df(trials):
    cols = ["method", "seed", "trial", "n_estimators", "max_depth", "min_samples_split", "score", "score_std",
            "accuracy_cv", "f1_macro", "balanced_accuracy", "latency_ms", "feasible", "eval_seconds"]
    df = pd.DataFrame(trials)
    return df[[c for c in cols if c in df.columns]].rename(columns={"score": f"score ({H.OBJECTIVE})"})


# ----------------------------------------------------------------------------
# Sidebar: input / search space
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Cấu hình")
mode = st.sidebar.radio("Chế độ", ["Chạy tối ưu (live)", "Kết quả đã lưu"])

if mode == "Chạy tối ưu (live)":
    dataset = "seer"
    st.sidebar.caption(H.DATASET_INFO[dataset])
    metric = st.sidebar.selectbox("Hàm mục tiêu (metric)", list(H.METRICS),
                                  index=list(H.METRICS).index(default_metric(dataset)),
                                  format_func=lambda m: H.METRICS[m], key=f"metric_{dataset}",
                                  help="SEER lệch lớp 85/15: F1-macro. Accuracy của 'đoán toàn bộ còn sống' đã là 0,847.")
    preset = st.sidebar.selectbox("Kịch bản", list(PRESETS))
    P = PRESETS[preset]
    st.sidebar.markdown("**Không gian tìm kiếm**")
    n_rng = st.sidebar.slider("n_estimators", 3, 300, P["n"], key=f"n_{preset}_{dataset}")
    d_rng = st.sidebar.slider("max_depth", 3, 30, (3, 30), key=f"d_{preset}")
    s_rng = st.sidebar.slider("min_samples_split", 2, 20, (2, 20), key=f"s_{preset}")
    st.sidebar.markdown("**Ràng buộc & ngân sách**")
    L = st.sidebar.slider("Ngưỡng latency L (ms/mẫu)", 0.5, 25.0, P["L"], 0.5, key=f"L_{preset}_{dataset}")
    B = st.sidebar.select_slider("Ngân sách B (số evaluation)", options=[8, 12, 18, 27], value=12,
                                 help="12 = lưới 3×2×2, 18 = 3×3×2 → Grid dùng đúng B điểm (công bằng)")
    methods = st.sidebar.multiselect("Phương pháp", ["grid", "random", "tpe"], ["grid", "random", "tpe"],
                                     format_func=lambda m: demo.LABELS[m])
    seed = st.sidebar.number_input("Seed", 0, 99, 0)
    run = st.sidebar.button("▶ Chạy tối ưu", type="primary")
    space = {"n_estimators": tuple(n_rng), "max_depth": tuple(d_rng), "min_samples_split": tuple(s_rng)}

    if run:
        if not methods:
            st.sidebar.error("Chọn ít nhất 1 phương pháp.")
        else:
            H.set_objective(metric)
            data = load_data(dataset)
            total = sum(len(H.grid_points(B, space)) if m == "grid" else B for m in methods)
            bar = st.progress(0.0, text="Đang chạy...")
            done = {"k": 0}
            trials = []
            for m in methods:
                def cb(res, m=m):
                    done["k"] += 1
                    flag = "✓" if res["feasible"] else "✗ vi phạm"
                    bar.progress(min(done["k"] / total, 1.0),
                                 text=f"{demo.LABELS[m]} — trial {res['trial']}: n={res['n_estimators']}, "
                                      f"d={res['max_depth']}, s={res['min_samples_split']} → {metric}={res['score']:.4f}, "
                                      f"lat={res['latency_ms']:.2f} ms {flag}")
                trials += H.run_search(m, data, B, L, space, seed=seed, verbose=False, callback=cb)
            bar.empty()
            st.session_state["result"] = dict(trials=trials, L=L, space=space, dataset=dataset, metric=metric,
                                              source=f"Live run — {H.DATASET_INFO[dataset].split(' — ')[0]} — {preset}")
else:
    dirs = sorted(os.path.dirname(p) for p in glob.glob("results/*/trials.csv"))
    if not dirs:
        st.sidebar.error("Chưa có results/*/trials.csv — hãy chạy `python demo.py full` trước.")
        st.stop()
    d = st.sidebar.selectbox("Thư mục kết quả", dirs)
    cfg_path = os.path.join(d, "config.json") if os.path.exists(os.path.join(d, "config.json")) else os.path.join(d, "summary.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    L0 = float(cfg["config"]["latency_ms"])
    L = st.sidebar.slider("Ngưỡng latency L (ms/mẫu) — đánh giá lại trên dữ liệu đã lưu", 0.5, 25.0, L0, 0.5,
                          help="Chính xác cho Grid/Random (quỹ đạo không phụ thuộc L); xấp xỉ cho TPE.")
    trials = H.read_csv(os.path.join(d, "trials.csv"))
    for t in trials:
        t["feasible"] = t["latency_ms"] <= L
    demo.recompute_best_so_far(trials, L)
    st.session_state["result"] = dict(trials=trials, L=L, space={k: tuple(v) for k, v in cfg["space"].items()},
                                      dataset=trials[0]["dataset"], metric=trials[0].get("metric") or "f1_macro",
                                      source=f"Đã lưu — {d}" + (f" (L đổi từ {L0:g} → {L:g} ms)" if L != L0 else ""))

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
st.title("Tối ưu siêu tham số Random Forest — Accuracy vs Latency")
st.caption("Nhóm 6 · Nhập môn tối ưu hóa · Grid Search vs Random Search vs TPE (Bayesian Optimization)")

with st.expander("📐 Problem formulation", expanded="result" not in st.session_state):
    st.latex(r"\max_{x=(n,d,s)\in\mathbb{Z}^3}\ \mathrm{Score}_{CV}(x)\quad"
             r"\text{s.t. } n_{lo}\le n\le n_{hi},\ 3\le d\le 30,\ 2\le s\le 20,\ "
             r"\mathrm{Latency}(x)\le L,\ N_{eval}\le B")
    st.markdown("- **Biến quyết định:** n = `n_estimators`, d = `max_depth`, s = `min_samples_split` (số nguyên)\n"
                "- **Mục tiêu:** F1-macro trung bình 5-fold CV trên train (3219 bệnh nhân; lệch lớp nên không dùng "
                "Accuracy); test 805 bệnh nhân chỉ chấm 1 lần ở cuối\n"
                "- **Ràng buộc:** miền biến, latency predict 1 mẫu (trung vị 40 lần) ≤ L, ngân sách B\n"
                "- **Trade-off:** thêm cây → có thể tăng accuracy nhưng latency tăng ~tuyến tính\n"
                "- **Baseline:** RF mặc định (n=100, max_depth=None) + Grid / Random cho TPE")

if "result" not in st.session_state:
    st.info("👈 Chọn kịch bản ở thanh bên rồi bấm **▶ Chạy tối ưu** (~20 giây – 1,5 phút), "
            "hoặc chuyển sang **Kết quả đã lưu**.")
    st.stop()

R = st.session_state["result"]
trials, L, space = R["trials"], R["L"], R["space"]
st.markdown(f"**Nguồn:** {R['source']} · **Miền:** n∈{list(space['n_estimators'])}, d∈{list(space['max_depth'])}, "
            f"s∈{list(space['min_samples_split'])} · **L = {L:g} ms**")

rep = H.analyze(trials, L, space)
DS, MET = R.get("dataset", "seer"), R.get("metric", "f1_macro")
H.set_objective(MET)
st.markdown(f"**Bộ dữ liệu:** {H.DATASET_INFO[DS]} · **Hàm mục tiêu:** {H.obj_label()}")
base, base_test = baseline_eval(DS, L, MET)
best = rep["best"]

c = st.columns(5)
if best:
    c[0].metric(f"{H.obj_label()} nghiệm", f"{best['score']:.4f}",
                f"{best['score'] - base['score']:+.4f} vs mặc định")
    c[1].metric("Latency nghiệm", f"{best['latency_ms']:.2f} ms",
                (f"nhanh hơn ×{base['latency_ms'] / best['latency_ms']:.1f}" if best["latency_ms"] <= base["latency_ms"]
                 else f"chậm hơn ×{best['latency_ms'] / base['latency_ms']:.1f}"), delta_color="off")
    c[2].metric("Slack latency", f"{rep['slack_ms']:.2f} ms",
                "BINDING" if rep["latency_binding"] else ("gần biên" if rep["latency_active"] else "không active"),
                delta_color="inverse" if rep["latency_binding"] else "off")
    c[3].metric("Cấu hình", f"n={best['n_estimators']}, d={best['max_depth']}, s={best['min_samples_split']}")
else:
    c[0].metric(f"{H.obj_label()} nghiệm", "—")
c[4].metric("% trial khả thi", f"{100 * rep['feasible_rate']:.0f}%", f"{rep['n_feasible']}/{rep['n_trials']}",
            delta_color="off")

tabs = st.tabs(["📊 Tổng hợp & giải thích", "📈 Hội tụ", "⚖️ Trade-off", "🗺️ Vùng khám phá",
                "🧾 Lịch sử trials", "📏 Scalability"])

with tabs[0]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rows = demo.summary_table(trials, L, space)
    df = pd.DataFrame([{
        "Phương pháp": demo.LABELS[r["method"]], "#seed": r["seeds"],
        f"{H.obj_label()} best (TB)": r["score_mean"], "± std (qua seed)": r["score_std"],
        "Median": r["score_median"], "IQR": r["score_iqr"],
        "Latency nghiệm (ms)": r["latency_mean"], "% khả thi": 100 * r["feasible_rate"],
        "Trial đạt best": r["first_hit_mean"], "Eval → ngưỡng": r["evals_to_threshold_mean"],
        "% seed đạt ngưỡng": 100 * r["reach_threshold_rate"], "Runtime (s)": r["runtime_mean"],
        "Cấu hình (seed đầu)": (f"n={r['best_seed0']['n_estimators']}, d={r['best_seed0']['max_depth']}, "
                                f"s={r['best_seed0']['min_samples_split']}") if r["best_seed0"] else "—",
    } for r in rows])
    st.dataframe(df.style.format({f"{H.obj_label()} best (TB)": "{:.4f}", "± std (qua seed)": "{:.4f}",
                                  "Latency nghiệm (ms)": "{:.2f}", "% khả thi": "{:.0f}%",
                                  "Median": "{:.4f}", "IQR": "{:.4f}", "Eval → ngưỡng": "{:.1f}",
                                  "% seed đạt ngưỡng": "{:.0f}%",
                                  "Trial đạt best": "{:.1f}", "Runtime (s)": "{:.1f}"}, na_rep="—"),
                 hide_index=True)
    stats = buf.getvalue().split(demo.SEP)[-1].strip()
    if stats:
        st.markdown("**Kiểm định thống kê (qua các seed)**")
        st.code(stats, language=None)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Giải thích nghiệm** — vì sao tốt? ràng buộc nào active?")
        st.code(H.explain(rep, L, space), language=None)
    with right:
        st.markdown("**So với baseline RF mặc định** (n=100, max_depth=None, s=2)")
        bdf = pd.DataFrame([
            {"": "Baseline mặc định", H.obj_label(): base["score"], "Latency (ms)": base["latency_ms"],
             "Khả thi?": "✓" if base["feasible"] else "✗ vi phạm L",
             "Test acc": base_test["test_accuracy"], "Test F1": base_test["test_f1_macro"],
             "Model (KB)": base_test["model_size_kb"]},
        ])
        if best:
            ft, vl = solution_check(DS, tuple((p, int(best[p])) for p in H.PARAMS), L)
            bdf.loc[1] = ["Nghiệm tối ưu", best["score"], best["latency_ms"], "✓", ft["test_accuracy"],
                          ft["test_f1_macro"], ft["model_size_kb"]]
        st.dataframe(bdf.style.format({H.obj_label(): "{:.4f}", "Latency (ms)": "{:.2f}", "Test acc": "{:.4f}",
                                       "Test F1": "{:.4f}", "Model (KB)": "{:.0f}"}),
                     hide_index=True)
        if best:
            dd = load_data(DS)
            n_test = len(dd.y_test)
            maj = max(dd.y_train.mean(), 1 - dd.y_train.mean())
            st.caption(f"Tham chiếu: đoán toàn bộ lớp đa số → Accuracy {maj:.3f}, F1-macro ≈ {maj / (1 + maj):.3f}. "
                       "Nếu Accuracy ≈ mức này thì mô hình gần như không học được gì — lý do dùng F1-macro cho SEER.")
            st.caption(f"Test chỉ chấm 1 lần sau khi chọn xong. Test có {n_test} mẫu → 1 mẫu = {100 / n_test:.2f}%; "
                       f"chênh lệch {abs(ft['test_accuracy'] - base_test['test_accuracy']) * n_test:.0f} mẫu. "
                       f"Độ sâu thực tế của cây: {ft['actual_max_depth']}. Latency khi chạy thật: "
                       f"{ft['test_latency_ms']:.2f} ms" + (" ⚠️ > L" if ft["test_latency_ms"] > L else ""))
            st.caption(f"Kiểm tra lại ràng buộc (7 lần đo): trung vị {vl['latency_median_ms']:.2f} ms, "
                       f"p90 {vl['latency_p90_ms']:.2f} ms, {100 * vl['feasible_share']:.0f}% số lần ≤ L"
                       + ("" if vl["feasible_share"] == 1 else " ⚠️ nghiệm sát biên L"))

with tabs[1]:
    st.pyplot(demo.plot_convergence(trials, os.path.join(TMP, "conv.png"), f"Hội tụ | L={L:g} ms"))
    st.caption("Best-so-far chỉ tính cấu hình khả thi. Nhiều seed → đường trung bình + vùng min–max. "
               "Đường càng sớm chạm đỉnh → phương pháp càng hiệu quả với ngân sách nhỏ.")
    if len({(t["method"], t["seed"]) for t in trials}) > len({t["method"] for t in trials}):
        st.pyplot(demo.plot_boxplot(trials, L, space, os.path.join(TMP, "box.png"), f"Phân phối qua seed | L={L:g} ms"))
        st.caption("Mỗi điểm = 1 seed. Không đại diện thuật toán bằng best run: so sánh trung vị, IQR và độ trải.")

with tabs[2]:
    st.pyplot(demo.plot_tradeoff(trials, L, best, os.path.join(TMP, "trade.png"), f"Trade-off | L={L:g} ms"))
    st.caption("Vạch đỏ = ngưỡng L; điểm rỗng = vi phạm; đường bậc thang = biên Pareto; ★ = nghiệm được chọn.")

with tabs[3]:
    st.pyplot(demo.plot_coverage(trials, space, os.path.join(TMP, "cov.png"), f"L={L:g} ms"))
    st.caption("Grid rải đều, Random rải ngẫu nhiên, TPE dồn mẫu về vùng tốt sau 5 điểm khởi tạo.")

with tabs[4]:
    tdf = to_df(trials)
    only_feas = st.checkbox("Chỉ hiện cấu hình khả thi")
    st.dataframe(tdf[tdf["feasible"]] if only_feas else tdf, hide_index=True)
    st.download_button("⬇ Tải trials.csv", tdf.to_csv(index=False).encode("utf-8"), "trials.csv", "text/csv")

with tabs[5]:
    png = "results/scalability/scalability.png"
    if st.button("Chạy lại phân tích scalability (~20 giây)"):
        import argparse
        with st.spinner("Đang đo..."), contextlib.redirect_stdout(io.StringIO()) as out:
            demo.cmd_scale(argparse.Namespace(n_values=[10, 25, 50, 100, 200, 300],
                                              fractions=[0.25, 0.5, 0.75, 1.0],
                                              out="results/scalability", show=False, dataset=DS))
        st.code(out.getvalue().split("Nhận xét")[-1], language=None)
    if os.path.exists(png):
        st.image(png)
        sc = "results/scalability/scalability.csv"
        if os.path.exists(sc):
            st.dataframe(pd.read_csv(sc)[[c for c in ["n_estimators", "max_depth", "metric", "score", "accuracy_cv", "latency_ms", "eval_seconds"] if c in pd.read_csv(sc).columns]],
                         hide_index=True)
    else:
        st.info("Chưa có kết quả — bấm nút ở trên.")
