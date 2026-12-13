# Phân tích cảm xúc đa khía cạnh bình luận khách hàng tiếng Việt bằng PhoBERT

Đồ án cuối kỳ học phần **Khoa học dữ liệu ứng dụng** (THU088)
Trường Đại học Khoa học Xã hội và Nhân văn – ĐHQG-HCM

- **Sinh viên:** Phạm Nguyễn Bích Tuyền – MSSV 2356210055
- **Giảng viên hướng dẫn:** ThS. Trần Đình Anh Huy

## Giới thiệu

Một bình luận như *“pin trâu, chụp ảnh đẹp nhưng giá hơi cao, nhân viên tư vấn nhiệt tình”* chứa nhiều nhận xét về nhiều khía cạnh khác nhau, có khen và có chê, nhưng doanh nghiệp thường chỉ nhìn thấy điểm sao trung bình. Đồ án tìm hiểu mô hình ngôn ngữ huấn luyện sẵn **PhoBERT** cho bài toán **phân tích cảm xúc đa khía cạnh** (Aspect-Based Sentiment Analysis): với mỗi bình luận, mô hình xác định khách hàng khen, chê hay trung tính ở từng khía cạnh trong **10 khía cạnh** của điện thoại (màn hình, camera, tính năng, pin, hiệu năng, bộ nhớ, thiết kế, giá, đánh giá chung, dịch vụ và phụ kiện).

- **Dữ liệu huấn luyện:** [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD), 11.122 bình luận điện thoại đã gán nhãn (7.786 huấn luyện / 1.112 kiểm định / 2.224 kiểm tra).
- **Mô hình so sánh:** Logistic Regression, SVM tuyến tính, Random Forest (TF-IDF), BiLSTM và PhoBERT-base.
- **Chạy thử thực tế:** 79 bình luận năm 2026 thu thập từ Thế Giới Di Động.
- **Ứng dụng:** giao diện web Streamlit.

## Kết quả chính

Kết quả trên tập kiểm tra UIT-ViSFD (2.224 bình luận):

| Mô hình | F1 macro | Recall lớp Chê | Thời gian huấn luyện |
|---|---|---|---|
| **PhoBERT (huấn luyện sẵn)** | **0,704** | **0,836** | 259,9 giây (GPU) |
| Logistic Regression | 0,627 | 0,611 | 48,3 giây (CPU) |
| SVM tuyến tính | 0,609 | 0,526 | 4 giây (CPU) |
| BiLSTM | 0,606 | 0,588 | 24,0 giây (GPU) |
| Random Forest | 0,465 | 0,262 | 172 giây (CPU) |

- PhoBERT tốt nhất ở cả 10 khía cạnh, và nhận ra **83,6%** lời chê, so với 61,1% của Logistic Regression.
- BiLSTM học từ đầu còn thua Logistic Regression, cho thấy lợi thế của PhoBERT đến từ tri thức ngôn ngữ đã học sẵn.
- Cân bằng dữ liệu bằng trọng số lớp tăng F1 macro của Logistic Regression thêm **0,065**, gấp khoảng 7 lần mức tăng do tinh chỉnh tham số.
- Trên 79 bình luận thực tế năm 2026, kiểm tra thủ công 30 bình luận cho thấy PhoBERT **đúng hoàn toàn 60%** và **đúng ít nhất một phần 93,3%**. Mô hình yếu hơn ở các chủ đề mới chưa có trong dữ liệu năm 2020, ví dụ chuyện máy chính hãng mang mã ZP/A.

![Tỷ lệ bình luận chê theo khía cạnh và dòng máy](images/ty_le_che_2026.png)

## Ứng dụng web

Ứng dụng Streamlit có ba chức năng:

1. **Phân tích một bình luận:** hiển thị từng khía cạnh được nhắc, nhãn khen / trung tính / chê và độ tin cậy.
2. **Phân tích file CSV:** chỉ số tổng quan, biểu đồ theo khía cạnh, bản đồ nhiệt tỷ lệ chê theo sản phẩm, bảng lọc và tải kết quả.
3. **Thông tin mô hình:** bảng so sánh năm mô hình và quy trình xử lý.

| Phân tích một bình luận | Phân tích file CSV |
|---|---|
| ![](images/app_binh_luan_tu_nhap.png) | ![](images/app_phan_tich_csv.png) |

## Cấu trúc thư mục

```
KHDL-ABSA-PhoBERT/
├── app.py                                   # Ứng dụng web Streamlit (Chương 4)
├── requirements.txt                         # Thư viện cần cài
├── notebooks/
│   ├── 01_ThongKeMoTa_ViSFD.ipynb           # Câu 1: đọc dữ liệu, thống kê mô tả
│   ├── 02_TienXuLy_ViSFD.ipynb              # Câu 2: làm sạch, teencode, tách từ, cân bằng dữ liệu
│   ├── 03_HuanLuyen_SoSanh_MoHinh.ipynb     # Câu 3: huấn luyện, tinh chỉnh, so sánh 5 mô hình
│   └── 04_ChayThuThucTe_va_UngDung.ipynb    # Mục 3.5 và Chương 4: chạy thử năm 2026, chạy ứng dụng
├── data/
│   ├── binh_luan_2026.csv                   # 79 bình luận thực tế năm 2026
│   └── kiem_tra_thu_cong_30_da_cham.csv     # Kết quả kiểm tra thủ công 30 bình luận
└── images/                                  # Ảnh giao diện ứng dụng và biểu đồ
```

Bộ dữ liệu UIT-ViSFD không được đưa vào kho này; notebook 01 tải trực tiếp từ kho gốc của nhóm tác giả.

## Cách chạy

Toàn bộ đồ án chạy trên **Google Colab** (nên chọn GPU T4):

1. Chạy lần lượt các notebook từ `01` đến `03`. Notebook `03` lưu mô hình PhoBERT đã tinh chỉnh vào Google Drive tại `MyDrive/DoAn_KHDL/phobert_absa/` (gồm `model.pt`, `config.json` và tokenizer).
2. Mở notebook `04`. Phần A chạy thử trên `data/binh_luan_2026.csv`; Phần B chạy ứng dụng web và in ra một đường link công khai để mở trên trình duyệt.

Chạy ứng dụng trên máy cá nhân (cần Python 3.10 trở lên và Java cho VnCoreNLP):

```bash
pip install -r requirements.txt
MODEL_DIR=/duong/dan/toi/phobert_absa streamlit run app.py
```

File mô hình `model.pt` nặng khoảng 500 MB, vượt giới hạn 100 MB của GitHub, nên không nằm trong kho này. Mô hình được lưu tại: *(https://drive.google.com/drive/folders/1iIkRUMTNhzcMtZViIzJVrzWmnoxlxS_4?usp=sharing)*

## Tài liệu tham khảo chính

- Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. *Findings of EMNLP 2020*, 1037–1042.
- Phan, L. L., và cộng sự (2021). SA2SL: From aspect-based sentiment analysis to social listening system for business intelligence. *KSEM 2021*.
- Vu, T., và cộng sự (2018). VnCoreNLP: A Vietnamese natural language processing toolkit. *NAACL 2018: Demonstrations*, 56–60.
