"""
rf_hpo.py — Lõi tối ưu siêu tham số Random Forest có ràng buộc latency.

Bài toán (theo Chương 3 báo cáo Nhóm 6):
    max  Score_CV(x)              x = (n_estimators, max_depth, min_samples_split) ∈ Z^3
         (Score = F1-macro mặc định vì SEER lệch lớp 85/15; có thể chọn Accuracy / Balanced accuracy)
    s.t. n_lo <= n <= n_hi, d_lo <= d <= d_hi, s_lo <= s <= s_hi
         Latency(x) <= L ms/mẫu    (ràng buộc cứng)
         số lần đánh giá <= B      (ngân sách)

Ba phương pháp: Grid Search, Random Search, Bayesian Optimization (TPE).
TPE dùng Optuna nếu đã cài; nếu không có Optuna (máy offline) sẽ tự dùng
MiniTPE cài sẵn trong file này — cùng ý tưởng, chạy không cần Internet.

Dữ liệu: SEER Breast Cancer (Kaggle: reihanenamdari/breast-cancer), file data/Breast_Cancer.csv
— tải một lần, sau đó chạy hoàn toàn offline.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

try:  # Optuna là tùy chọn
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

PARAMS = ("n_estimators", "max_depth", "min_samples_split")
SHORT = {"n_estimators": "n", "max_depth": "d", "min_samples_split": "s"}
DEFAULT_SPACE = {"n_estimators": (50, 300), "max_depth": (3, 30), "min_samples_split": (2, 20)}
DEFAULT_RF = {"n_estimators": 100, "max_depth": None, "min_samples_split": 2}  # cấu hình mặc định sklearn
SPLIT_SEED = 42          # cố định cách chia train/test và fold cho MỌI phương pháp
K_FOLDS = 5
LAT_ROWS = 40            # số mẫu validation dùng để đo latency
LAT_WARMUP = 5


# ----------------------------------------------------------------------------
# Dữ liệu
# ----------------------------------------------------------------------------
@dataclass
class Data:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    folds: list = field(default_factory=list)


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEER_CSV = os.path.join(DATA_DIR, "Breast_Cancer.csv")


def load_seer(return_X_y=True):
    """Đọc SEER Breast Cancer và tạo X thô (chưa one-hot).

    Quan trọng: Race và Marital Status được giữ ở dạng category tại đây.
    One-hot encoding sẽ được fit CHỈ trên tập train trong load_data(), sau khi
    chia Train/Test, để tránh dùng thông tin phân phối category của tập Test.
    """
    import pandas as pd
    if not os.path.exists(SEER_CSV):
        raise FileNotFoundError(
            f"Không thấy {SEER_CSV}. Hãy đặt file Breast_Cancer.csv vào thư mục data/. "
            "Xem data/README_DATASET.txt để biết nguồn và cách kiểm tra."
        )
    df = pd.read_csv(SEER_CSV)
    df.columns = [str(c).strip() for c in df.columns]
    required = [
        "Age", "Race", "Marital Status", "T Stage", "N Stage", "6th Stage",
        "Grade", "A Stage", "Tumor Size", "Estrogen Status", "Progesterone Status",
        "Regional Node Examined", "Reginol Node Positive", "Survival Months", "Status"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset SEER thiếu các cột bắt buộc: {missing}")
    if len(df) != 4024:
        warnings.warn(f"Dataset có {len(df)} dòng, khác 4024 dòng theo mô tả nguồn. Hãy kiểm tra phiên bản dữ liệu.")

    # Chuẩn hóa chuỗi trước khi mã hóa.
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype(str).str.strip()

    grade_map = {"1": 1, "2": 2, "3": 3, "anaplastic; Grade IV": 4}
    X = pd.DataFrame({
        "Age": pd.to_numeric(df["Age"], errors="coerce"),
        "Tumor Size": pd.to_numeric(df["Tumor Size"], errors="coerce"),
        "Regional Node Examined": pd.to_numeric(df["Regional Node Examined"], errors="coerce"),
        "Regional Node Positive": pd.to_numeric(df["Reginol Node Positive"], errors="coerce"),
        "T Stage": df["T Stage"].map({"T1": 1, "T2": 2, "T3": 3, "T4": 4}),
        "N Stage": df["N Stage"].map({"N1": 1, "N2": 2, "N3": 3}),
        "6th Stage": df["6th Stage"].map({"IIA": 1, "IIB": 2, "IIIA": 3, "IIIB": 4, "IIIC": 5}),
        "Grade": df["Grade"].map(grade_map),
        "A Stage Distant": (df["A Stage"] == "Distant").astype(int),
        "Estrogen Positive": (df["Estrogen Status"] == "Positive").astype(int),
        "Progesterone Positive": (df["Progesterone Status"] == "Positive").astype(int),
        "Race": df["Race"],
        "Marital Status": df["Marital Status"],
    })
    bad = X.isna().sum()
    bad = bad[bad > 0]
    if len(bad):
        raise ValueError("Có giá trị thiếu/không mã hóa được ở các cột: " + str(bad.to_dict()))
    labels = set(df["Status"].unique())
    if not labels.issubset({"Alive", "Dead"}) or len(labels) != 2:
        raise ValueError(f"Cột Status phải gồm đúng Alive và Dead; hiện có: {sorted(labels)}")
    y = (df["Status"] == "Dead").astype(int).values
    return X, y


DATASETS = {"seer": load_seer}
DATASET_INFO = {
    "seer": "SEER Breast Cancer (Kaggle) — 4024 bệnh nhân; 11 biến số/mã hóa + one-hot Race và Marital Status; nhãn Alive/Dead",
}

# ----------------------------------------------------------------------------
# Hàm mục tiêu (metric được tối ưu). 'score' trong mọi trial = metric này.
# ----------------------------------------------------------------------------
METRICS = {"accuracy": "Accuracy_CV", "f1_macro": "F1-macro_CV", "balanced_accuracy": "Balanced-Acc_CV"}
OBJECTIVE = "f1_macro"   # SEER lệch lớp 85/15 -> F1-macro là mặc định


def set_objective(name: str):
    global OBJECTIVE
    if name not in METRICS:
        raise ValueError(f"metric phải thuộc {list(METRICS)}")
    OBJECTIVE = name


def obj_label() -> str:
    return METRICS[OBJECTIVE]


def load_data(name: str = "seer", train_fraction: float = 1.0, split_seed: int = SPLIT_SEED) -> Data:
    """Chia Train/Test trước; fit one-hot chỉ trên Train; Test được căn theo cột Train.

    train_fraction < 1 chỉ dùng cho scalability (lấy một phần train, giữ nguyên test).
    split_seed khác 42 dùng cho thí nghiệm tổng quát hóa; các phương pháp trong
    cùng một thí nghiệm vẫn dùng chung split.
    """
    import pandas as pd
    X, y = DATASETS[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=split_seed
    )
    if train_fraction < 1.0:
        Xtr, _, ytr, _ = train_test_split(
            Xtr, ytr, train_size=train_fraction, stratify=ytr, random_state=split_seed
        )

    # Học danh sách cột one-hot từ train; category chưa từng thấy trong train
    # sẽ không được dùng để tạo feature từ test (reindex -> bỏ cột lạ).
    cat_cols = [c for c in ("Race", "Marital Status") if c in Xtr.columns]
    Xtr = pd.get_dummies(Xtr, columns=cat_cols, dtype=int)
    Xte = pd.get_dummies(Xte, columns=cat_cols, dtype=int)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    if list(Xtr.columns) != list(Xte.columns):
        raise RuntimeError("Train/Test không có cùng cấu trúc đặc trưng sau one-hot encoding.")

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=split_seed)
    return Data(name, Xtr.to_numpy(dtype=float), Xte.to_numpy(dtype=float),
                np.asarray(ytr), np.asarray(yte), list(skf.split(Xtr, ytr)))



# ----------------------------------------------------------------------------
# Hàm đánh giá một cấu hình (hộp đen, không có gradient)
# ----------------------------------------------------------------------------
def make_model(x: dict, seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=x["n_estimators"], max_depth=x["max_depth"],
                                  min_samples_split=x["min_samples_split"],
                                  random_state=seed, n_jobs=-1)


def measure_latency(model, X_rows: np.ndarray) -> float:
    """Latency = trung vị thời gian predict MỘT mẫu (batch=1, 1 luồng), ms/mẫu.
    Có warm-up; dùng trung vị để ít bị nhiễu bởi hệ điều hành."""
    model.set_params(n_jobs=1)
    for i in range(LAT_WARMUP):
        model.predict(X_rows[i % len(X_rows)][None, :])
    times = []
    for row in X_rows:
        t0 = time.perf_counter()
        model.predict(row[None, :])
        times.append(time.perf_counter() - t0)
    model.set_params(n_jobs=-1)
    return 1000.0 * float(np.median(times))


def evaluate(x: dict, data: Data, latency_ms: float) -> dict:
    """5-fold CV trên tập train -> Accuracy, F1-macro; đo latency trên fold validation đầu tiên."""
    t0 = time.perf_counter()
    accs, f1s, bals, lat = [], [], [], None
    for k, (tr, va) in enumerate(data.folds):
        m = make_model(x).fit(data.X_train[tr], data.y_train[tr])
        pred = m.predict(data.X_train[va])
        accs.append(accuracy_score(data.y_train[va], pred))
        f1s.append(f1_score(data.y_train[va], pred, average="macro"))
        bals.append(balanced_accuracy_score(data.y_train[va], pred))
        if k == 0:  # cùng một quy trình đo cho mọi cấu hình, mọi phương pháp
            lat = measure_latency(m, data.X_train[va][:LAT_ROWS])
    sc = {"accuracy": accs, "f1_macro": f1s, "balanced_accuracy": bals}[OBJECTIVE]
    return {**x,
            "accuracy_cv": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "f1_macro": float(np.mean(f1s)), "balanced_accuracy": float(np.mean(bals)),
            "score": float(np.mean(sc)), "score_std": float(np.std(sc)), "metric": OBJECTIVE,
            "latency_ms": lat,
            "feasible": bool(lat <= latency_ms), "eval_seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------
# Quy tắc xếp hạng (dùng chung): nghiệm khả thi luôn hơn nghiệm vi phạm
# ----------------------------------------------------------------------------
def rank_key(t: dict, latency_ms: float):
    """Khóa sắp xếp tăng dần = tốt hơn.
    Khả thi: theo Score (metric mục tiêu) giảm dần, hòa thì latency thấp hơn thắng.
    Vi phạm: luôn xếp sau, vi phạm ít hơn thì tốt hơn."""
    if t["feasible"]:
        return (0, -t["score"], t["latency_ms"])
    return (1, t["latency_ms"] - latency_ms, -t["score"])


# ----------------------------------------------------------------------------
# Các bộ sinh cấu hình
# ----------------------------------------------------------------------------
def grid_points(budget: int, space: dict) -> list[dict]:
    """Lưới đều trên miền; chọn số mức (a,b,c) sao cho a*b*c lớn nhất nhưng <= B.
    Ưu tiên nhiều mức hơn cho n_estimators và max_depth."""
    best = (1, 1, 1)
    for a in range(1, budget + 1):
        for b in range(1, a + 1):
            for c in range(1, b + 1):
                if a * b * c <= budget and (a * b * c, -(a - c)) > (best[0] * best[1] * best[2], -(best[0] - best[2])):
                    best = (a, b, c)
    levels = {}
    for p, k in zip(PARAMS, best):
        lo, hi = space[p]
        levels[p] = sorted(set(int(round(v)) for v in np.linspace(lo, hi, k))) if k > 1 else [int(round((lo + hi) / 2))]
    return [{"n_estimators": n, "max_depth": d, "min_samples_split": s}
            for n in levels["n_estimators"] for d in levels["max_depth"] for s in levels["min_samples_split"]]


def random_point(rng: np.random.Generator, space: dict) -> dict:
    return {p: int(rng.integers(space[p][0], space[p][1] + 1)) for p in PARAMS}


class MiniTPE:
    """TPE tối giản (độc lập từng chiều, giống mặc định của Optuna).
    - n_startup cấu hình đầu: lấy mẫu ngẫu nhiên.
    - Sau đó: chia lịch sử thành nhóm TỐT (top gamma) và XẤU theo rank_key,
      ước lượng mật độ Parzen l(x) (tốt) và g(x) (xấu) trên miền nguyên,
      sinh n_candidates từ l(x), chọn ứng viên có l(x)/g(x) lớn nhất."""

    def __init__(self, space, latency_ms, seed=0, n_startup=5, n_candidates=24, gamma=0.25, use_constraint=True):
        self.space, self.L = space, latency_ms
        self.rng = np.random.default_rng(seed)
        self.n_startup, self.n_candidates, self.gamma = n_startup, n_candidates, gamma
        self.use_constraint = use_constraint  # False = ablation: TPE "mù" ràng buộc, chỉ nhìn score

    def _density(self, obs, lo, hi):
        grid = np.arange(lo, hi + 1)
        bw = max(1.0, (hi - lo) / max(2.0, 2.0 * len(obs) ** 0.5))  # băng thông giảm dần khi có nhiều quan sát
        dens = np.full(len(grid), 1.0 / len(grid))                  # prior đều (giữ khả năng khám phá)
        for o in obs:
            dens = dens + np.exp(-0.5 * ((grid - o) / bw) ** 2)
        return grid, dens / dens.sum()

    def suggest(self, history: list[dict]) -> dict:
        if len(history) < self.n_startup:
            return random_point(self.rng, self.space)
        if self.use_constraint:
            ranked = sorted(history, key=lambda t: rank_key(t, self.L))
        else:
            ranked = sorted(history, key=lambda t: -t["score"])
        n_good = max(1, math.ceil(self.gamma * len(ranked)))
        good, bad = ranked[:n_good], ranked[n_good:]
        cands = [dict() for _ in range(self.n_candidates)]
        score = np.zeros(self.n_candidates)
        for p in PARAMS:
            lo, hi = self.space[p]
            grid, l = self._density([t[p] for t in good], lo, hi)
            _, g = self._density([t[p] for t in bad], lo, hi)
            idx = self.rng.choice(len(grid), size=self.n_candidates, p=l)
            for c, i in zip(cands, idx):
                c[p] = int(grid[i])
            score += np.log(l[idx]) - np.log(g[idx])
        return cands[int(np.argmax(score))]


# ----------------------------------------------------------------------------
# Chạy một phương pháp
# ----------------------------------------------------------------------------
def run_search(method: str, data: Data, budget: int, latency_ms: float, space: dict,
               seed: int = 0, verbose: bool = True, log_csv: str | None = None,
               callback=None) -> list[dict]:
    """callback(trial_dict) được gọi sau mỗi lần đánh giá (dashboard dùng để vẽ thanh tiến độ)."""
    trials: list[dict] = []
    best = None
    t_start = time.perf_counter()

    def record(res):
        nonlocal best
        if res["feasible"] and (best is None or rank_key(res, latency_ms) < rank_key(best, latency_ms)):
            best = res
        res.update(dataset=data.name, method=method, seed=seed, trial=len(trials) + 1,
                   best_feasible_score_so_far=best["score"] if best else float("nan"),
                   elapsed_seconds=time.perf_counter() - t_start)
        trials.append(res)
        if callback:
            callback(res)
        if verbose:
            flag = "OK " if res["feasible"] else "VI PHẠM"
            print(f"  [{method:6s}] #{res['trial']:2d} n={res['n_estimators']:3d} d={res['max_depth']:2d} "
                  f"s={res['min_samples_split']:2d} | {OBJECTIVE}={res['score']:.4f} "
                  f"lat={res['latency_ms']:5.2f}ms {flag} | best={res['best_feasible_score_so_far']:.4f}")

    if method == "grid":
        for x in grid_points(budget, space):
            record(evaluate(x, data, latency_ms))
    elif method == "random":
        rng = np.random.default_rng(seed)
        for _ in range(budget):
            record(evaluate(random_point(rng, space), data, latency_ms))
    elif method in ("tpe", "tpe_nocons") and HAS_OPTUNA:
        # tpe_nocons = ablation: cùng TPE nhưng KHÔNG báo ràng buộc cho sampler (chỉ lọc khả thi khi chọn nghiệm)
        use_cons = method == "tpe"
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

        def objective(trial):
            x = {p: trial.suggest_int(p, *space[p]) for p in PARAMS}
            res = evaluate(x, data, latency_ms)
            violation = res["latency_ms"] - latency_ms          # <= 0 là khả thi
            if use_cons:
                if NEW_API:
                    trial.set_constraint("latency", violation)      # Optuna >= 5: set_constraint(key, value)
                else:
                    trial.set_user_attr("constraint", (violation,))  # Optuna 3.x / 4.x
            record(res)
            return res["score"]

        NEW_API = hasattr(optuna.trial.Trial, "set_constraint")
        extra = {} if (NEW_API or not use_cons) else {"constraints_func": lambda t: t.user_attrs["constraint"]}
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=5, **extra)
        optuna.create_study(direction="maximize", sampler=sampler).optimize(objective, n_trials=budget)
    elif method in ("tpe", "tpe_nocons"):
        tpe = MiniTPE(space, latency_ms, seed=seed, use_constraint=(method == "tpe"))
        for _ in range(budget):
            record(evaluate(tpe.suggest(trials), data, latency_ms))
    else:
        raise ValueError(method)

    if log_csv:
        write_csv(trials, log_csv)
    return trials


CSV_COLS = ["dataset", "method", "seed", "trial", "n_estimators", "max_depth", "min_samples_split",
            "metric", "score", "score_std", "accuracy_cv", "accuracy_std", "f1_macro", "balanced_accuracy",
            "latency_ms", "feasible", "eval_seconds", "elapsed_seconds", "best_feasible_score_so_far"]


def write_rows(rows: list[dict], path: str):
    """Ghi danh sách dict bất kỳ ra CSV (cột = hợp các khóa)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_csv(trials: list[dict], path: str, append: bool = False):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not (append and os.path.exists(path))
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(trials)


def read_csv(path: str) -> list[dict]:
    """Đọc trials.csv. Tương thích file cũ (chưa có cột score/metric): score = accuracy_cv."""
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "trial", "n_estimators", "max_depth", "min_samples_split"):
                r[k] = int(r[k])
            if not r.get("score"):
                r["score"], r["score_std"], r["metric"] = r["accuracy_cv"], r["accuracy_std"], "accuracy"
            # Tương thích CSV cũ: tên cột cũ ghi "accuracy" nhưng thực tế lưu objective score.
            if not r.get("best_feasible_score_so_far") and r.get("best_feasible_accuracy_so_far"):
                r["best_feasible_score_so_far"] = r["best_feasible_accuracy_so_far"]
            for k in ("score", "score_std", "accuracy_cv", "accuracy_std", "f1_macro", "balanced_accuracy",
                      "latency_ms", "eval_seconds", "elapsed_seconds", "best_feasible_score_so_far"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
            r["feasible"] = r["feasible"] == "True"
            out.append(r)
    return out


def environment() -> dict:
    import sklearn, scipy, matplotlib, pandas
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "optuna": optuna.__version__ if HAS_OPTUNA else "không cài (dùng MiniTPE)",
            "cpu": platform.processor() or platform.machine(), "os": platform.platform(),
            "cpu_count": os.cpu_count(), "objective": OBJECTIVE}


# ----------------------------------------------------------------------------
# Phân tích nghiệm: vì sao tốt? ràng buộc nào active?
# ----------------------------------------------------------------------------
def pareto_front(trials: list[dict]) -> list[dict]:
    """Các điểm không bị trội: không có điểm nào vừa latency thấp hơn vừa accuracy cao hơn."""
    pts = sorted(trials, key=lambda t: (t["latency_ms"], -t["score"]))
    front, best_acc = [], -1.0
    for t in pts:
        if t["score"] > best_acc + 1e-12:
            front.append(t)
            best_acc = t["score"]
    return front


def analyze(trials: list[dict], latency_ms: float, space: dict, active_tol: float = 0.10) -> dict:
    feas = [t for t in trials if t["feasible"]]
    rep = {"n_trials": len(trials), "n_feasible": len(feas),
           "feasible_rate": len(feas) / len(trials) if trials else 0.0, "best": None}
    if not feas:
        rep["message"] = (f"KHÔNG có cấu hình nào thỏa latency <= {latency_ms} ms. Tập khả thi rỗng "
                          "(trong các điểm đã thử) -> phải nới ngưỡng hoặc thu hẹp miền n.")
        return rep
    best = min(feas, key=lambda t: rank_key(t, latency_ms))
    unconstrained = max(trials, key=lambda t: (t["score"], -t["latency_ms"]))
    rep["best"] = best
    rep["slack_ms"] = latency_ms - best["latency_ms"]
    rep["latency_active"] = rep["slack_ms"] <= active_tol * latency_ms
    rep["latency_binding"] = unconstrained["score"] > best["score"] + 1e-12
    rep["unconstrained_best"] = unconstrained
    rep["bounds_active"] = [f"{p} = {best[p]} (chạm cận {'dưới' if best[p] == space[p][0] else 'trên'})"
                            for p in PARAMS if best[p] in space[p]]
    # Các cấu hình "ngang ngửa": cách best không quá 1 độ lệch chuẩn CV
    rep["near_best"] = sorted([t for t in feas if t["score"] >= best["score"] - best["score_std"]],
                              key=lambda t: t["latency_ms"])
    return rep


def explain(rep: dict, latency_ms: float, space: dict) -> str:
    """Diễn giải bằng lời để nhóm đọc khi demo."""
    L = []
    L.append(f"Đã đánh giá {rep['n_trials']} cấu hình, {rep['n_feasible']} khả thi "
             f"({100 * rep['feasible_rate']:.0f}%) với ngưỡng latency <= {latency_ms} ms/mẫu.")
    if rep["best"] is None:
        L.append(rep["message"])
        return "\n".join(L)
    b = rep["best"]
    L.append(f"NGHIỆM: n_estimators={b['n_estimators']}, max_depth={b['max_depth']}, "
             f"min_samples_split={b['min_samples_split']}")
    L.append(f"  {obj_label()} (mục tiêu) = {b['score']:.4f} ± {b['score_std']:.4f} | Accuracy = {b['accuracy_cv']:.4f} "
             f"| F1-macro = {b['f1_macro']:.4f} | Balanced-Acc = {b.get('balanced_accuracy', float('nan')):.4f} "
             f"| latency = {b['latency_ms']:.2f} ms/mẫu")
    L.append("1) Vì sao nghiệm này tốt?")
    L.append(f"   - Có {obj_label()} cao nhất trong số các cấu hình THỎA ràng buộc latency "
             "(cấu hình vi phạm không bao giờ được chọn).")
    L.append(f"   - Có {len(rep['near_best'])} cấu hình nằm trong ±1 độ lệch chuẩn CV của nghiệm -> khác biệt "
             "nhỏ hơn nhiễu CV; nếu cần nhanh hơn, có thể chọn cấu hình nhanh nhất trong nhóm này:")
    f = rep["near_best"][0]
    L.append(f"     n={f['n_estimators']}, d={f['max_depth']}, s={f['min_samples_split']} -> "
             f"{OBJECTIVE}={f['score']:.4f}, lat={f['latency_ms']:.2f} ms")
    L.append("2) Ràng buộc nào active?")
    if rep["latency_binding"]:
        u = rep["unconstrained_best"]
        L.append(f"   - Latency: ACTIVE/BINDING. Nếu bỏ ràng buộc, điểm tốt nhất là n={u['n_estimators']}, "
                 f"d={u['max_depth']}, s={u['min_samples_split']} ({OBJECTIVE}={u['score']:.4f}) nhưng "
                 f"latency={u['latency_ms']:.2f} ms > {latency_ms} ms -> ràng buộc đã thay đổi nghiệm.")
    else:
        cut = 1 - rep["feasible_rate"]
        state = "GẦN BIÊN / ACTIVE" if rep["latency_active"] else "KHÔNG active"
        L.append(f"   - Latency: {state} (slack = {rep['slack_ms']:.2f} ms = {100 * rep['slack_ms'] / latency_ms:.0f}% ngưỡng).")
        if cut > 0:
            L.append(f"     Ràng buộc đã loại {100 * cut:.0f}% cấu hình đã thử, nhưng KHÔNG binding: không cấu hình vi phạm "
                     f"nào có {obj_label()} cao hơn nghiệm -> bỏ ràng buộc cũng không cho nghiệm tốt hơn (trong các điểm đã thử).")
        else:
            L.append("     Mọi cấu hình đều khả thi -> ngưỡng này lỏng trên máy hiện tại; thử siết ngưỡng để thấy trade-off.")
    if rep["bounds_active"]:
        L.append("   - Cận miền tìm kiếm active: " + "; ".join(rep["bounds_active"]) +
                 " -> nghiệm nằm sát biên; với n và s nên cân nhắc mở rộng miền theo chiều đó. "
                 "Với max_depth ở cận trên: kiểm tra độ sâu thực tế của cây (in bên dưới) — "
                 "nếu cây không sâu tới mức đó thì cận này không thực sự ràng buộc.")
    else:
        L.append("   - Không có cận miền nào active (nghiệm nằm bên trong miền tìm kiếm).")
    L.append("   - Ngân sách B: luôn active (dừng khi đủ B lần đánh giá).")
    return "\n".join(L)


def final_test(x: dict, data: Data) -> dict:
    """Fit lại trên toàn bộ train, đánh giá test ĐÚNG MỘT LẦN (không dùng để chọn cấu hình)."""
    import pickle
    m = make_model(x).fit(data.X_train, data.y_train)
    pred = m.predict(data.X_test)
    return {"test_accuracy": accuracy_score(data.y_test, pred),
            "test_f1_macro": f1_score(data.y_test, pred, average="macro"),
            "test_balanced_accuracy": balanced_accuracy_score(data.y_test, pred),
            "test_latency_ms": measure_latency(m, data.X_test[:LAT_ROWS]),
            "actual_max_depth": int(max(e.tree_.max_depth for e in m.estimators_)),
            # Chỉ số triển khai: kích thước mô hình (pickle) và tổng số nút của rừng
            "model_size_kb": len(pickle.dumps(m)) / 1024,
            "total_nodes": int(sum(e.tree_.node_count for e in m.estimators_))}


def verify_latency(x: dict, data: Data, latency_ms: float, repeats: int = 7) -> dict:
    """Kiểm tra lại ràng buộc của NGHIỆM CUỐI: latency đo có nhiễu (~±30%), một lần đo chưa đủ để khẳng định
    nghiệm khả thi. Fit lại trên toàn bộ train (đúng mô hình sẽ triển khai), đo `repeats` lần độc lập."""
    m = make_model(x).fit(data.X_train, data.y_train)
    runs = [measure_latency(m, data.X_test[:LAT_ROWS]) for _ in range(repeats)]
    return {"latency_runs_ms": runs, "latency_median_ms": float(np.median(runs)),
            "latency_p90_ms": float(np.percentile(runs, 90)), "latency_max_ms": float(np.max(runs)),
            "feasible_share": float(np.mean([r <= latency_ms for r in runs])),
            "safe_at_80pct_L": bool(np.percentile(runs, 90) <= 0.8 * latency_ms)}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
