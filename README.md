# Demo: Tối ưu siêu tham số Random Forest, cân bằng chất lượng và latency
Nhóm 6 · Nhập môn tối ưu hóa · Bộ dữ liệu: **SEER Breast Cancer (Kaggle)** · Grid Search vs Random Search vs Bayesian Optimization (TPE)

## 1. Bài toán

```
max   F1-macro_CV(x)                      x = (n, d, s) ∈ Z³
s.t.  50 ≤ n ≤ 300   (n_estimators)
      3 ≤ d ≤ 30     (max_depth)
      2 ≤ s ≤ 20     (min_samples_split)
      Latency(x) ≤ L = 20 ms/mẫu         ← ràng buộc cứng
      số lần đánh giá ≤ B                 ← ngân sách
```
- **Biến quyết định:** 3 siêu tham số nguyên của Random Forest.
- **Mục tiêu:** F1-macro trung bình qua 5-fold CV trên tập train. Có thể đổi sang Accuracy hoặc Balanced accuracy bằng `--metric` (xem mục 2 để biết vì sao chọn F1-macro).
- **Ràng buộc:** miền biến; latency dự đoán **một mẫu** (batch = 1) không vượt L; tối đa B lần đánh giá.
- **Trade-off:** thêm cây và tăng độ sâu có thể làm F1 tốt hơn, nhưng latency tăng gần tuyến tính theo số cây (khoảng 0,04 ms/cây trên máy thử).
- Đây là bài toán **hộp đen**: không có gradient, biến nguyên, và mỗi lần đánh giá tốn 5 lượt huấn luyện cộng một lượt đo latency.

## 2. Dữ liệu và tiền xử lý

**Nguồn:** SEER Breast Cancer, Kaggle `reihanenamdari/breast-cancer` (https://www.kaggle.com/datasets/reihanenamdari/breast-cancer). File `data/Breast_Cancer.csv` đã có sẵn trong thư mục, nên demo **không cần Internet**.

- 4.024 bệnh nhân nữ, ung thư vú thể ống và tiểu thùy xâm lấn, chẩn đoán trong giai đoạn 2006–2010 (chương trình SEER của NCI, Mỹ).
- **Nhãn:** `Status`, gồm Alive 3.408 và Dead 616. Mục tiêu là dự đoán tử vong (Dead = 1). **Lớp lệch: chỉ 15,3% tử vong.**
- **Chia dữ liệu:** train 3.219 / test 805 (80/20, stratify, `random_state=42`).

**Tiền xử lý** (hàm `load_seer` trong `rf_hpo.py`):

| Cột | Xử lý | Lý do |
|---|---|---|
| `Survival Months` | **Bỏ** | **Rò rỉ nhãn**: chỉ biết sau khi có kết cục. Người tử vong trung bình 45,6 tháng, người còn sống 75,9 tháng, nên giữ lại thì mô hình đoán đúng nhờ "nhìn trộm" đáp án |
| `differentiate` | Bỏ | Trùng thông tin với `Grade` |
| T Stage, N Stage, 6th Stage, Grade | Mã hóa thứ bậc (T1→1, …) | Có thứ tự tự nhiên |
| A Stage, Estrogen Status, Progesterone Status | 0/1 | Nhị phân |
| Race, Marital Status | One-hot | Không có thứ tự |
| Age, Tumor Size, Regional Node Examined/Positive | Giữ nguyên | Số; Random Forest không cần chuẩn hóa |

Kết quả: **19 đặc trưng**, không có ô thiếu.

**Vì sao mục tiêu là F1-macro, không phải Accuracy?** Đoán toàn bộ bệnh nhân "còn sống" đã đạt Accuracy **0,847**, trong khi Random Forest chỉ đạt 0,843–0,856. Accuracy gần như không phân biệt được mô hình tốt với mô hình vô dụng. Với dự đoán toàn lớp đa số, F1-macro chỉ khoảng **0,46**, nên F1 phản ánh đúng khả năng nhận ra ca tử vong. Script luôn in thêm Accuracy và Balanced accuracy để đối chiếu.

## 3. Cấu trúc thư mục

| File / thư mục | Vai trò |
|---|---|
| `rf_hpo.py` | Lõi: đọc và mã hóa dữ liệu, hàm đánh giá, 3 bộ tìm kiếm, quy tắc xếp hạng có ràng buộc, phân tích nghiệm |
| `demo.py` | Script dòng lệnh: `run` (chạy nhanh), `full` (nhiều seed), `show` (mở kết quả đã lưu), `scale` (scalability) |
| `dashboard.py` | **Dashboard Streamlit**: chỉnh input bằng thanh trượt, bấm chạy, xem nghiệm, hội tụ, trade-off và giải thích (dùng chung code với script) |
| `demo.ipynb` | Notebook trình chiếu, gọi lại đúng code của script |
| `supplement_experiments.py` | Thí nghiệm bổ sung cho Chương 4: test theo từng seed, độ nhạy theo L và theo B, ablation, tổng quát hóa qua split |
| `data/Breast_Cancer.csv` | Bộ SEER tải từ Kaggle |
| `results/full/` | Thực nghiệm chính, B = 18, Grid 1 lưới và Random/TPE 10 seed |
| `results/scalability/` | Kết quả đo chi phí theo số cây và kích thước dữ liệu |
| `results/supplement/`, `threshold_sensitivity/`, `budget_sensitivity/`, `ablation/`, `split_generalization/` | Kết quả thí nghiệm bổ sung đã có trong gói ZIP |
| `results/requirements-lock.txt` | Phiên bản thư viện ghi nhận khi chạy thực nghiệm |

## 4. Pipeline

1. Đọc CSV, mã hóa (mục 2), chia train/test 80/20 theo stratify, `random_state=42`: **giống nhau cho mọi phương pháp**.
2. Tạo 5 fold `StratifiedKFold` cố định trên train.
3. Bộ tìm kiếm đề xuất cấu hình x, chạy 5-fold CV để tính F1-macro (mục tiêu), Accuracy và Balanced accuracy.
4. Đo latency: lấy mô hình của fold 1, dự đoán **từng mẫu một** (batch = 1, 1 luồng) trên 40 mẫu validation, có 5 lần warm-up, lấy **trung vị** (ms/mẫu).
5. Ghi mỗi trial một dòng vào `trials.csv`; chỉ cập nhật best nếu cấu hình thỏa ràng buộc.
6. Lặp đến khi đủ B lần đánh giá.
7. Huấn luyện lại nghiệm trên toàn bộ train, chấm tập test **đúng một lần**.

**Xử lý ràng buộc** (dùng chung cho cả 3 phương pháp): cấu hình khả thi luôn xếp trên cấu hình vi phạm. Giữa các cấu hình khả thi, F1 cao hơn thắng, nếu hòa thì latency thấp hơn thắng. Giữa các cấu hình vi phạm, cấu hình vi phạm ít hơn thắng.
- **Grid:** lưới đều a·b·c điểm. Ngân sách chọn **bằng đúng kích thước lưới** (B = 18 = 3×3×2; B = 12 = 3×2×2), nên cả 3 phương pháp dùng đúng cùng số lần đánh giá.
- **Random:** lấy mẫu đều ngẫu nhiên trong miền.
- **TPE:**
  - Có Optuna ≥ 5: dùng `trial.set_constraint("latency", Latency − L)`. Có Optuna 3–4: dùng `TPESampler(constraints_func=...)`. Code tự nhận phiên bản.
  - Không có Optuna: dùng `MiniTPE` viết sẵn trong `rf_hpo.py`, chạy được hoàn toàn offline.
  - Cả Random và TPE đều có 5 điểm khởi tạo ngẫu nhiên.
- **Baseline không tối ưu:** RandomForest mặc định của scikit-learn (n = 100, max_depth = None, s = 2), đánh giá bằng cùng quy trình.

## 5. Cài đặt (làm ở nhà, trước buổi demo)

```bash
python -m pip install -r requirements.txt    # numpy, scikit-learn, matplotlib, pandas, scipy, streamlit
python -m pip install optuna                 # tùy chọn (không có thì dùng MiniTPE)

python demo.py full                                                                 # KB1, 10 seed: ~10 phút (máy thử)
# Có thể chạy thêm kịch bản L=2 ms nếu muốn nghiên cứu vùng khả thi hẹp:
python demo.py full --n-range 5 300 --latency-ms 2 --budget 12 --out results/full_scenario3
python demo.py scale                                                                # ~30 giây
```
### 5b. Thí nghiệm bổ sung cho Chương 4 (chạy ở nhà, lưu sẵn)

```bash
# 4.4  Bảng test theo phương pháp: mỗi seed chọn nghiệm bằng CV -> chấm test -> mean ± std (vài phút)
python supplement_experiments.py summarize --trials results/full/trials.csv --out results/supplement
# Nếu đã chạy thêm kịch bản L=2 ms:
# python supplement_experiments.py summarize --trials results/full_scenario3/trials.csv --out results/supplement_scenario3

# 4.7/4.8  Độ nhạy theo ngưỡng L trên thực nghiệm chính đã lưu, không chạy lại
python supplement_experiments.py threshold --dir results/full --out results/threshold_sensitivity

# 4.8  Độ nhạy theo ngân sách B ∈ {8, 12, 18, 27} (lâu, ~30–60 phút)
python supplement_experiments.py budget --out results/budget_sensitivity

# 4.9  Ablation: TPE có / không biết ràng buộc latency (KB3, 10 seed, ~10 phút)
python supplement_experiments.py ablation --n-range 5 300 --latency-ms 2 --out results/ablation

# 4.6  Tổng quát hóa: 3 cách chia train/test × 5 seed (~15 phút)
python supplement_experiments.py split --out results/split_generalization
```
| Lệnh | Trả lời câu hỏi |
|---|---|
| `summarize` | Nghiệm của từng phương pháp có giữ được chất lượng trên test không? Khoảng cách CV − Test lớn đến đâu (thiên lệch chọn lọc)? |
| `threshold` | Siết / nới L thì nghiệm và % khả thi đổi thế nào? Triển khai trên thiết bị chậm k lần ≈ siết L xuống L/k |
| `budget` | Tăng ngân sách gấp đôi thì kết quả thay đổi thế nào? Phương pháp nào hưởng lợi nhiều nhất? |
| `ablation` | Lợi thế của TPE đến từ đâu: từ mô hình mật độ, hay từ việc nó "biết" ràng buộc? (`tpe_nocons` = cùng TPE nhưng xếp hạng chỉ theo score) |
| `split` | Kết luận TPE > Random có phụ thuộc cách chia dữ liệu không? |

> ⚠️ **Latency phụ thuộc phần cứng.** Kết quả trong `results/` được chạy trên máy thử 2 nhân. Laptop demo của nhóm chậm hơn khoảng 2,5 lần (rừng 268 cây đo được 38,8 ms). Vì vậy **cần chạy lại 3 lệnh trên ngay trên laptop demo** (đóng các ứng dụng nặng khi chạy), rồi lấy số liệu mới cho báo cáo. Thời gian chạy trên laptop sẽ lâu hơn số ghi ở trên.

## 6. Dashboard (cách demo khuyên dùng)

```bash
python -m streamlit run dashboard.py     # trình duyệt tự mở http://localhost:8501, chạy hoàn toàn offline
```
- **Thanh bên:**
  - chọn chế độ *Chạy tối ưu (live)* hoặc *Kết quả đã lưu*;
  - chọn hàm mục tiêu (mặc định F1-macro) và kịch bản KB1/KB2/KB3 hoặc *Tùy chỉnh*;
  - kéo thanh trượt để đổi miền n, d, s, ngưỡng L và ngân sách B (8/12/18/27, bằng đúng số điểm lưới);
  - chọn phương pháp và seed, rồi bấm **▶ Chạy tối ưu**.
- **Hàng chỉ số:** F1 của nghiệm (kèm chênh lệch so với RF mặc định), latency, slack (BINDING / gần biên / không active), cấu hình, % trial khả thi.
- **Các tab:** Tổng hợp & giải thích (bảng, kiểm định thống kê, baseline, test) · Hội tụ · Trade-off · Vùng khám phá · Lịch sử trials · Scalability.
- **Chế độ *Kết quả đã lưu*:** mở `results/full`, `results/full_scenario3`, …; kéo thanh L để thấy tập khả thi và nghiệm thay đổi ngay mà không phải chạy lại. Đây là phương án dự phòng khi thiếu thời gian.

## 7. Kịch bản demo (~8–10 phút)

Các con số dưới đây đo trên **máy thử**. Trên laptop demo, số liệu sẽ khác (xem mục 5). Một số bảng số liệu ví dụ cũ trong các kịch bản demo chỉ mang tính minh họa; số liệu chính thức của ZIP hiện tại là các file trong `results/full` và `results/supplement`.

### Kịch bản 1: Cấu hình gốc (n ∈ [50, 300], L = 20 ms)
```bash
python demo.py run --out results/scenario1
```
| Phương pháp | F1-macro_CV | Cấu hình | Latency | % khả thi |
|---|---|---|---|---|
| Grid | 0,580 | n=300, d=30, s=2 | 14,5 ms | 100% |
| Random | 0,579 | n=190, d=29, s=7 | 6,2 ms | 100% |
| **TPE** | **0,586** | n=249, d=29, s=2 | 10,3 ms | 100% |
| RF mặc định | 0,566 | n=100 | 4,2 ms | ✓ |

- *Constraint nào active?* Trên máy thử, latency **không active** (slack ≈ 9,7 ms). Cận dưới `s = 2` active. Độ sâu thực tế của cây là 29, đúng bằng max_depth, nên cận độ sâu cũng có tác dụng. **Trên laptop chậm hơn khoảng 2,5 lần**, rừng 249 cây sẽ mất khoảng 25 ms, vượt 20 ms, nên khi đó ràng buộc sẽ binding.
- *Tại sao nghiệm tốt?* F1 cao nhất trong các cấu hình khả thi; tốt hơn RF mặc định 0,02 F1 (cỡ 1 độ lệch chuẩn CV), đổi lại **chậm hơn khoảng 2,5 lần**.
- *Trên test:* F1 0,558 so với 0,550 của mặc định; Accuracy 0,844 so với 0,840 (chênh 3/805 mẫu).

### Kịch bản 2: Siết ràng buộc (L = 5 ms)
```bash
python demo.py run --latency-ms 5 --out results/scenario2
```
| Phương pháp | F1-macro_CV | Cấu hình | Latency | % khả thi |
|---|---|---|---|---|
| Grid | 0,568 | n=50, d=30, s=20 | 2,1 ms | 33% |
| Random | 0,570 | n=58, d=24, s=15 | 2,0 ms | 17% |
| **TPE** | **0,582** | n=71, d=13, s=3 | 2,4 ms | **67%** |

- Ràng buộc **loại 61%** số cấu hình đã thử. Grid mất 2/3 ngân sách vì các cột n = 175 và 300 đều vi phạm. TPE học được vùng khả thi nên 67% số lượt thử là hợp lệ.
- Nghiệm của TPE vừa **tốt hơn** RF mặc định (+0,016 F1) vừa **nhanh hơn khoảng 1,8 lần**.
- Latency vẫn chưa binding: trong các điểm đã thử, không cấu hình vi phạm nào có F1 cao hơn nghiệm.

### Kịch bản 3: Siết mạnh và mở rộng miền (n ∈ [5, 300], L = 2 ms) ⭐

Đây là kịch bản minh họa có thể chạy thêm để quan sát vùng khả thi hẹp. Nó **chưa có kết quả trong thư mục `results` của ZIP hiện tại**, vì vậy không sử dụng số liệu minh họa cũ trong tài liệu này làm kết quả báo cáo.

```bash
python demo.py run --n-range 5 300 --latency-ms 2 --out results/scenario3
python demo.py full --n-range 5 300 --latency-ms 2 --budget 12 --out results/full_scenario3
```

Sau khi chạy, mới được phép đưa bảng kết quả và nhận xét của kịch bản này vào báo cáo.

### Kịch bản dự phòng: kết quả đã lưu trong gói ZIP
```bash
python demo.py show --dir results/full
python demo.py show --dir results/ablation
python demo.py show --dir results/full --latency-ms 5
```
Đổi `--latency-ms` sẽ đánh giá lại tính khả thi trên các trial đã lưu. Kết quả chính xác với Grid/Random (quỹ đạo của chúng không phụ thuộc L) và chỉ là xấp xỉ với TPE.

**Kết quả thực nghiệm chính hiện có** (F1-macro CV, trung bình qua seed): Grid = 0,5823; Random = 0,5826 ± 0,0023; TPE = 0,5859 ± 0,0029. Wilcoxon ghép cặp theo seed cho TPE–Random: p = 0,0195. Test F1-macro trung bình: Grid = 0,5577; Random = 0,5577 ± 0,0069; TPE = 0,5566 ± 0,0067. Vì vậy không kết luận TPE thắng trên Test; kết quả CV và Test phải được thảo luận riêng.

**Lưu ý:** Các số liệu kịch bản KB3/L=2 ms trong phần mô tả demo là ví dụ/kết quả từ lần chạy khác, không có trong thư mục `results` của ZIP hiện tại. Không sử dụng các số đó làm kết quả chính thức nếu chưa chạy lại kịch bản tương ứng.

### Scalability
```bash
python demo.py scale
```
- **Theo số cây** (d = 30, s = 2): trong lần đo đã đóng gói, n tăng từ 10 lên 300 thì thời gian một evaluation tăng từ 0,22 lên 3,33 s (×15,1), latency tăng từ 0,48 lên 9,89 ms/mẫu.
- **Theo dữ liệu** (n = 100): số mẫu train tăng từ 804 lên 3.219 (×4) thì thời gian evaluation tăng từ 0,85 lên 1,19 s (×1,4) trên môi trường đo này.
- **Tổng chi phí tìm kiếm** ≈ B × 5 lượt huấn luyện, tăng tuyến tính theo B; đây là ước lượng, thời gian thực tế phụ thuộc cấu hình máy.
- Việc chi phí tăng mạnh khi dữ liệu lên hàng trăm nghìn mẫu (huấn luyện RF tốn khoảng O(n·N·log N)) mới là **suy luận lý thuyết, chưa được đo**.

## 8. Đọc output

- **Bảng tổng hợp:** F1 tốt nhất (trung bình ± độ lệch chuẩn qua các seed) · latency của nghiệm · % cấu hình khả thi · *trial đạt best* (tốc độ hội tụ) · runtime.
- **`*_convergence.png`:** best-so-far (chỉ tính cấu hình khả thi) theo số trial; vùng tô là min–max qua các seed.
- **`*_tradeoff.png`:** mọi cấu hình trên mặt phẳng latency–F1; điểm rỗng là vi phạm; vạch đỏ là L; đường bậc thang là biên Pareto; ★ là nghiệm được chọn.
- **`*_search_space.png`:** các điểm mỗi phương pháp đã thử trên mặt phẳng (n, d); màu là F1; viền đỏ là vi phạm.
- **`*_boxplot.png`** (khi có nhiều seed): phân phối F1 tốt nhất và % trial khả thi qua các seed; mỗi điểm là một seed.
- **Cột `median [IQR]`:** trung vị và khoảng tứ phân vị qua seed (ít nhạy với seed ngoại lai hơn mean ± std). std dùng ddof = 1.
- **Cột `eval→ngưỡng`:** số evaluation trung bình để lần đầu đạt ngưỡng chung (= F1 mà Grid đạt sau cả ngân sách), kèm số seed đạt được ngưỡng. Đây là chỉ số "evaluations to threshold" của mục 10 hướng dẫn.
- **Kích thước mô hình:** in cùng đoạn đánh giá test (KB khi pickle và tổng số nút), chỉ số triển khai bên cạnh latency.
- **Đoạn "GIẢI THÍCH NGHIỆM":** vì sao nghiệm tốt; latency active/binding hay không (và đã loại bao nhiêu % cấu hình); cận nào active; có cấu hình nhanh hơn nằm trong ±1 độ lệch chuẩn CV hay không.
- **Đoạn baseline:** mốc "đoán toàn lớp đa số", RF mặc định, và so sánh trên tập test.
- **`results/*/trials.csv`:** mỗi trial một dòng, dùng để vẽ bảng và hình cho Chương 4.
- **`results/*/<tag>_report.txt` và `<tag>_summary.csv`:** toàn bộ phần in ra (bảng, kiểm định, giải thích nghiệm, test) và bảng tổng hợp dạng CSV, được lưu tự động sau mỗi lần `run` / `full` / `show`. Mọi con số trong báo cáo phải truy được về hai file này.

## 9. Đối chiếu tiêu chí chấm

| Tiêu chí | Đáp ứng ở đâu |
|---|---|
| Decision variables, objective, constraints/trade-off | Mục 1; đầu mỗi lần chạy in miền và ngưỡng L; đoạn "Ràng buộc nào active?"; hình `_tradeoff.png` |
| Baseline hợp lý | (a) **RF mặc định** (không tối ưu) và mốc **đoán toàn lớp đa số**; (b) **Grid và Random Search** làm baseline cho TPE, cùng ngân sách, cùng cách chia dữ liệu, cùng quy tắc ràng buộc |
| Tiêu chí đánh giá rõ ràng | F1-macro_CV là mục tiêu (có giải thích vì sao); latency (batch = 1, trung vị) là ràng buộc; Accuracy và Balanced accuracy để đối chiếu; test chỉ chấm một lần |
| Runtime | Cột `runtime(s)`; `eval_seconds` và `elapsed_seconds` trong CSV |
| Convergence | `_convergence.png`, cột "trial đạt best" |
| Stability | `results/full`: Random/TPE **10 seed**, mean ± std, median [IQR], **boxplot**; Wilcoxon signed-rank ghép cặp theo seed; Grid là lưới tất định nên chỉ có 1 lần |
| Scalability | `python demo.py scale` → `scalability.png` |
| Latency / triển khai | Đo cho mọi cấu hình, so với L, % trial khả thi, latency khi chạy trên tập test, **kích thước mô hình** |
| 4.6 Tổng quát hóa | `results/split_generalization` (3 split khác nhau); kiểm định Wilcoxon theo seed được lưu ở `split_statistics_wilcoxon.csv` |
| 4.7 Robustness (constraint thay đổi) | `supplement_experiments.py threshold`; `demo.py show --latency-ms` |
| 4.8 Sensitivity | `threshold` (theo L) và `budget` (theo B) |
| 4.9 Ablation | `supplement_experiments.py ablation`: TPE vs TPE không ràng buộc vs Random |
| Không dùng best run | `summarize`: test chấm trên nghiệm của **từng seed**, báo mean ± std, không gộp seed rồi lấy max |
| Kết luận gắn với bằng chứng | Mục 10 |

## 10. Kết luận gắn với bằng chứng (SEER, máy thử)

**Bối cảnh AI/CNTT:** mô hình dự đoán nguy cơ tử vong phục vụ suy luận trực tuyến, nơi mỗi yêu cầu phải được trả lời dưới L ms. Tối ưu siêu tham số ở đây là chọn mô hình **đủ tốt và đủ nhanh để triển khai**, với số lần thử có hạn.

| Kết luận | Bằng chứng | Mức độ chắc chắn |
|---|---|---|
| Accuracy không phù hợp làm mục tiêu trên SEER | Đoán toàn lớp đa số đạt Accuracy ≈ 0,8468; RF mặc định CV Accuracy ≈ 0,8462, nhưng F1-macro thấp hơn | Có cơ sở từ phân bố nhãn lệch lớp |
| Tối ưu hóa **cải thiện F1** so với RF mặc định | CV: nghiệm tốt nhất toàn bộ đạt 0,5896 so với baseline 0,5660; Test trung bình Random/TPE khoảng 0,5566–0,5577 so với baseline 0,5499 | Cải thiện nhỏ trên Test; báo cáo cả CV và Test |
| Có trade-off chất lượng–tốc độ thật | Nghiệm tốt nhất CV có latency 13,60 ms so với baseline khoảng 3,40 ms; đổi tốc độ lấy điểm F1 cao hơn | Phụ thuộc phần cứng và phép đo latency |
| **TPE có điểm CV trung bình cao hơn Random trong lần chạy này** | F1-macro CV: 0,5859 so với 0,5826; Wilcoxon ghép cặp theo seed p = 0,0195 | Có bằng chứng thống kê trong lần chạy này; không khẳng định tổng quát ngoài dataset/cấu hình đã thử |
| TPE tốt hơn trên Test? | Test F1-macro: TPE 0,5566 so với Random 0,5577 | Không có bằng chứng TPE tốt hơn; không xếp hạng chỉ dựa vào CV |
| Với L = 20 ms, ràng buộc hầu như không binding | 376/378 trial khả thi; nghiệm tốt nhất có latency 13,60 ms (slack 6,40 ms) | Dựa trên lần chạy hiện tại; phụ thuộc phần cứng |
| Bài toán vốn khó | F1-macro CV tốt nhất khoảng 0,59 và Balanced Accuracy khoảng 0,57 | Chỉ mô tả kết quả trên bộ dữ liệu này; không suy rộng sang ứng dụng chẩn đoán |
| Kết quả tổng quát hóa sang split khác | `results/split_generalization/split_generalization.csv` và `split_generalization.png` | Đã có dữ liệu; cần diễn giải theo bảng kết quả thực tế |
| Kết quả tổng quát hóa sang dữ liệu khác | Chưa thử | **Giả thuyết** |
| Kết quả trên thiết bị chậm hơn | `results/threshold_sensitivity` (thiết bị chậm k lần ≈ L/k) | Xấp xỉ với TPE; chính xác với Grid/Random |

**Hai lưu ý trung thực:**
1. **Thiên lệch chọn lọc:** điểm CV tốt nhất là kết quả của quá trình tìm kiếm và có thể lạc quan hơn điểm Test. Bảng `method_aggregate_with_test.csv` vì vậy báo cáo kết quả Test theo từng seed, không gộp seed rồi chọn một "best" duy nhất.
2. **Nhiễu đo latency:** thời gian phụ thuộc phần cứng và tải hệ thống; nên đo lặp và để biên an toàn khi triển khai, ví dụ tối ưu với 0,8·L.

## 11. Thiết kế thực nghiệm công bằng (trang 10 của hướng dẫn)

| Yêu cầu | Cách thực hiện |
|---|---|
| Cùng dataset, cùng preprocessing | SEER, cùng hàm `load_seer` (bỏ cột rò rỉ, mã hóa giống nhau) cho mọi phương pháp |
| Cùng split / cùng fold | Train/test 80/20 với `random_state=42`; 5 fold `StratifiedKFold` cố định, tạo một lần và dùng chung |
| Cùng metric, cùng hướng | max F1-macro_CV; cùng hàm `rank_key` (cấu hình khả thi luôn xếp trước) |
| Cùng budget | B = 18 (KB1) hoặc B = 12 (KB2/KB3), **bằng đúng kích thước lưới Grid** |
| Cùng hardware | Mọi run chạy tuần tự trên cùng một máy; thông tin máy lưu trong `config.json` / `summary.json` |
| Nhiều seed | **10 seed** cho Random và TPE. Grid tất định nên chạy 1 lần. RF dùng `random_state=0` cố định để seed chỉ ảnh hưởng đến quá trình tìm kiếm |
| Không dùng test để chọn | Chọn nghiệm và so sánh phương pháp chỉ dựa trên CV; test chấm một lần sau cùng |
| Lưu history | Mỗi trial một dòng trong `trials.csv`; `show` vẽ lại hội tụ từ CSV |

## 12. Câu hỏi có thể bị hỏi

- **Vì sao bỏ cột Survival Months?** Đây là rò rỉ nhãn: số tháng sống chỉ biết sau khi có kết cục, và người tử vong có số tháng thấp hơn hẳn. Giữ lại thì mô hình đạt điểm rất cao nhưng vô dụng khi dự đoán thật.
- **Vì sao dùng F1-macro thay vì Accuracy?** Lớp lệch 85/15: đoán toàn bộ "còn sống" đã đạt Accuracy 0,847. F1-macro tính trung bình chất lượng trên cả hai lớp, nên phạt mô hình bỏ qua ca tử vong.
- **Vì sao latency là ràng buộc chứ không cộng vào hàm mục tiêu?** Yêu cầu nghiệp vụ là "phản hồi ≤ L". Cộng trọng số vào mục tiêu sẽ phải chọn hệ số tùy ý mà vẫn không đảm bảo thỏa ngưỡng.
- **Vì sao không chọn theo kết quả trên tập test?** Như vậy là rò rỉ dữ liệu. Test chỉ được chấm một lần sau khi đã chọn xong cấu hình.
- **Các cấu hình chênh nhau 0,005 F1 có thực sự khác nhau không?** Chênh lệch nhỏ cần được đặt cạnh độ lệch chuẩn qua fold và qua seed. Trong thực nghiệm hiện có, TPE–Random được so sánh bằng Wilcoxon ghép cặp theo seed (p = 0,0195); đây là bằng chứng cho lần chạy và cấu hình này, không phải kết luận tổng quát.
- **F1 chỉ khoảng 0,58 có phải là kém không?** Đó là giới hạn của dữ liệu lâm sàng (không có dữ liệu gen hay điều trị). Đồ án đánh giá **phương pháp tối ưu**, không nhằm xây dựng mô hình chẩn đoán.
- **Vì sao đo latency theo trung vị, batch = 1?** Batch = 1 mô phỏng dự đoán trực tuyến từng yêu cầu; trung vị ít bị ảnh hưởng bởi các lần hệ điều hành chen ngang.
- **Latency trên test khác lúc tìm kiếm?** Mô hình được huấn luyện lại trên toàn bộ train (nhiều dữ liệu hơn nên cây lớn hơn một chút), cộng thêm nhiễu đo. Nếu vượt L, script sẽ cảnh báo.

## 13. Phân công nhóm (bắt buộc nộp kèm minh chứng)

| Thành viên | Vai trò | Phần việc / file chính | Minh chứng |
|---|---|---|---|
| SV1 — *(điền tên)* | Mô hình hóa + baseline + dữ liệu | `load_seer`, phát biểu bài toán, baseline RF mặc định, Chương 1–2 | commit / nhật ký |
| SV2 — *(điền tên)* | Thuật toán + code | `rf_hpo.py` (Grid/Random/TPE/MiniTPE, `rank_key`), `dashboard.py`, Chương 3 | commit / nhật ký |
| SV3 — *(điền tên)* | Thực nghiệm + phân tích | `demo.py full/scale`, `supplement_experiments.py`, hình/bảng, Chương 4 | commit / nhật ký |
| Cả nhóm | | Discussion, slide, demo, Q&A | |

## 14. Checklist offline
- [ ] `python -m streamlit run dashboard.py` và `python demo.py show --dir results/full` chạy được khi đã **tắt Wi-Fi**
- [ ] `data/Breast_Cancer.csv` có trong thư mục
- [ ] Đã chạy lại 2 lệnh `full` và lệnh `scale` trên laptop demo; số liệu trong báo cáo lấy từ đó
- [ ] Đã chạy các lệnh ở mục 5b; mọi bảng/hình trong báo cáo tái tạo được từ `results/`
- [ ] `python -m pip freeze > requirements-lock.txt` trên laptop demo để ghi phiên bản thư viện (tiêu chí Tái lập)
- [ ] Mở sẵn các PNG trong `results/` phòng khi không chạy được Python
- [ ] Nếu không có Optuna, output sẽ dùng "MiniTPE" (bình thường, không phải lỗi)


## Kiem tra du lieu truoc khi chay (ban cap nhat)

1. Dat file `Breast_Cancer.csv` vao `data/` theo huong dan trong `data/README_DATASET.txt`.
2. Chay `python validate_dataset.py` de kiem tra cot, nhan, so dong va gia tri thieu.
3. Chi khi validator bao `PASS` moi chay cac lenh demo/thi nghiem.

**Luu y ve tien xu ly:** phien ban hien tai tach Train/Test truoc khi one-hot encoding.
Danh sach cot one-hot duoc hoc tu Train; Test duoc can cot theo Train. `Survival Months`
khong duoc su dung lam feature de tranh ro ri nhan.

### Chay tren Windows

- Thi nghiem chinh (10 seed): double-click `run_core_windows.bat` hoac chay trong CMD.
- Thi nghiem bo sung: sau khi thi nghiem chinh hoan tat, chay `run_supplements_windows.bat`.
- Khong dien so lieu tu README vao bao cao. Hay trich so lieu tu cac file trong `results/` sau khi chay tren dataset that.

### Trang thai tai nguyen

ZIP nay khong dong goi du lieu SEER goc do kich thuoc va dieu kien phan phoi. Nhom phai bo sung
`data/Breast_Cancer.csv` tu nguon da khai bao. Cac ket qua thuc nghiem chinh thuc cung chi duoc tao
sau khi co file CSV nay va chay cac script.


Sau khi hoàn tất thí nghiệm chính, chạy `python verify_results.py`. Script kiểm tra các file đầu ra, số seed, số trial và tính hợp lệ cơ bản của metric; nó không thay thế việc kiểm tra nội dung và diễn giải kết quả.


## Cập nhật kiểm tra kết quả (phiên bản hiệu chỉnh)

- Các cột `acc_mean`, `acc_std`, `acc_median`, `acc_iqr`, `acc_min`, `acc_max` trong bảng tổng hợp cũ thực chất là **điểm hàm mục tiêu F1-macro**. Khi chạy lại báo cáo, code mới xuất tên `score_mean`, `score_std`, `score_median`, `score_iqr`, `score_min`, `score_max`.
- Cột quỹ đạo hội tụ đã đổi tên thành `best_feasible_score_so_far` để phản ánh đúng objective score (mặc định F1-macro), không nhầm với Accuracy.
- Kiểm định thống kê được đổi sang **Wilcoxon signed-rank ghép cặp theo seed** cho TPE–Random và TPE–TPE không ràng buộc, khi có đủ cặp seed.
- Chạy thí nghiệm Scalability bằng `run_scalability_windows.bat`; kết quả được lưu tại `results/scalability/`.
- CSV kết quả cũ vẫn được đọc tương thích; để xuất báo cáo/biểu đồ với tên cột mới, chạy lại lệnh `python demo.py show --dir results/full` và `python supplement_experiments.py summarize --trials results/full/trials.csv --out results/supplement`.
