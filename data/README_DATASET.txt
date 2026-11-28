DATASET SEER BREAST CANCER
==========================

File can co: data/Breast_Cancer.csv

Nguon du lieu duoc khai bao trong ma nguon:
- Kaggle: https://www.kaggle.com/datasets/reihanenamdari/breast-cancer
- Mo ta bo du lieu: du lieu benh nhan ung thu vu tu SEER Program cua National Cancer Institute (NCI),
  ban cap nhat SEER thang 11/2017; bo du lieu cong bo gom 4.024 mau.
- Trang metadata thay the co mo ta nguon va tai nguyen: https://data.poltekkes-smg.ac.id/en_GB/dataset/breast-cancer

CACH CHUAN BI
1. Tai bo du lieu tu trang Kaggle o tren (can tai khoan Kaggle neu trang yeu cau dang nhap).
2. Giai nen neu file tai ve la ZIP.
3. Dat dung file CSV co ten Breast_Cancer.csv vao thu muc data/ nay.
4. Chay: python validate_dataset.py
5. Neu validator bao PASS, moi chay cac thi nghiem.

CAC COT BAT BUOC
Age, Race, Marital Status, T Stage, N Stage, 6th Stage, Grade, A Stage,
Tumor Size, Estrogen Status, Progesterone Status, Regional Node Examined,
Reginol Node Positive, Survival Months, Status

Luu y khoa hoc:
- Status la nhan du doan: Alive/Dead.
- Survival Months bi loai khoi feature vi day la thong tin ket cuc/theo doi, co nguy co ro ri nhan.
- Cot differentiate khong duoc dua vao feature trong phien ban nay vi trung lap thong tin voi Grade.
- One-hot encoding Race va Marital Status duoc fit sau khi tach Train/Test, chi tren Train.
- Khong dua file du lieu benh nhan vao kho cong khai neu chua kiem tra dieu kien su dung va quyen chia se.
- Khong dien ket qua mau vao bao cao. So lieu phai duoc tao tu lan chay thuc te tren file CSV da xac minh.
