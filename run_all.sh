#!/usr/bin/env bash
# Tái tạo TOÀN BỘ kết quả trong results/ (mọi bảng/hình của báo cáo) trên máy hiện tại.
# Chạy trên laptop demo: bash run_all.sh   (tổng ~1,5–2 giờ; có thể chạy từng dòng riêng)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
python -m pip freeze > results/requirements-lock.txt          # ghi phiên bản thư viện (tái lập)

# 3 kịch bản demo (seed 0, B = 12)
python demo.py run --out results/scenario1
python demo.py run --latency-ms 5 --out results/scenario2
python demo.py run --n-range 5 300 --latency-ms 2 --out results/scenario3

# Thí nghiệm chính: 10 seed
python demo.py full                                                                 # KB1, B = 18
python demo.py full --n-range 5 300 --latency-ms 2 --budget 12 --out results/full_scenario3

# Scalability
python demo.py scale

# Chương 4 bổ sung
python supplement_experiments.py summarize --trials results/full/trials.csv --out results/supplement
python supplement_experiments.py summarize --trials results/full_scenario3/trials.csv --out results/supplement_scenario3
python supplement_experiments.py threshold --dir results/full_scenario3 --out results/threshold_sensitivity
python supplement_experiments.py ablation --n-range 5 300 --latency-ms 2 --out results/ablation
python supplement_experiments.py split --out results/split_generalization
python supplement_experiments.py budget --out results/budget_sensitivity      # lâu nhất, để cuối

echo "Xong. Mọi số liệu trong báo cáo phải lấy từ results/ vừa tạo."
