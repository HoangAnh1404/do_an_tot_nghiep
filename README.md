# Phát hiện thay đổi công trình từ ảnh vệ tinh

Mã nguồn đồ án **“Phân đoạn và phát hiện thay đổi sử dụng đất đô thị hóa bằng ảnh vệ tinh”**, tập trung vào phát hiện thay đổi công trình nhị phân trên **LEVIR-CD**.

Mô hình chính là **ChangeFormerV6**; **FCN–ResNet50 Early Fusion** được sử dụng làm đối chứng. Đầu vào gồm hai ảnh RGB đã đồng đăng ký; đầu ra là mặt nạ với `0`: không thay đổi công trình và `1`: có thay đổi công trình.

## Kết quả trên LEVIR-CD

Đánh giá trên toàn bộ **128 cặp ảnh test**, ở độ phân giải gốc. Cả hai mô hình khởi tạo ngẫu nhiên, huấn luyện 100 epoch; checkpoint được chọn theo F1 của lớp thay đổi trên tập validation.

| Mô hình | Precision (%) | Recall (%) | F1 (%) | IoU (%) |
| --- | ---: | ---: | ---: | ---: |
| **ChangeFormerV6** | 79,81 | 84,85 | **82,25** | **69,86** |
| FCN–ResNet50 | 85,66 | 56,95 | 68,41 | 51,99 |

![So sánh kết quả dự đoán trên LEVIR-CD](figures/levir_qualitative_test/comparison.png)

## Cài đặt

Môi trường đã sử dụng: **Python 3.8.20, PyTorch 1.10.1 / CUDA 11.3, torchvision 0.11.2**. Các lệnh dưới đây chạy từ thư mục gốc của repository.

```powershell
git clone https://github.com/HoangAnh1404/do_an_tot_nghiep.git
cd do_an_tot_nghiep
conda activate changeformer
python -m pip install -r requirements-project.txt matplotlib==3.7.5
```

Nếu chưa có môi trường `changeformer`, tạo môi trường Python 3.8 và cài bộ PyTorch tương ứng theo [hướng dẫn chính thức](https://pytorch.org/get-started/previous-versions/#v1101). Nếu môi trường hiện tại đã chạy được, tiếp tục sử dụng bộ PyTorch/CUDA đó.

## Chuẩn bị dữ liệu

Tải [LEVIR-CD gốc](https://justchenhao.github.io/LEVIR/), giải nén theo cấu trúc:

```text
data/LEVIR_CD/
├── train/
│   ├── A/          # Ảnh thời điểm trước
│   ├── B/          # Ảnh thời điểm sau
│   └── label/      # Mặt nạ thay đổi
├── val/
│   ├── A/
│   ├── B/
│   └── label/
└── test/
    ├── A/
    ├── B/
    └── label/
```

Giữ nguyên split **445 train / 64 val / 128 test**. Ba tệp của mỗi mẫu trong `A`, `B`, `label` phải có cùng tên. Nhãn trên đĩa được giải mã về `0/1`; công trình tồn tại ổn định thuộc lớp `0`.

## Huấn luyện

Kiểm tra nhanh ChangeFormer với **10 cập nhật trọng số**:

```powershell
python -m src.urbanchange train --config configs/changeformer_levir_smoke.json --run-dir results/smoke_levir_run1
```

Huấn luyện ChangeFormer hoặc mô hình đối chứng FCN:

```powershell
python -m src.urbanchange train --config configs/changeformer_levir_train.json --run-dir results/changeformer_levir_run1
python -m src.urbanchange train --config configs/fcn_levir_train.json --run-dir results/fcn_levir_run1
```

Nếu bị gián đoạn khi train, sử dụng `resume`:

```powershell
python -m src.urbanchange train --config configs/changeformer_levir_train.json --run-dir results/changeformer_levir_run1 --resume results/changeformer_levir_run1/last.pt
```

Tham số được điều chỉnh trong `configs/`: patch `256×256`, batch `1`, `num_workers=0`, CrossEntropy, AdamW và AMP trên CUDA. Mỗi thí nghiệm lưu `history.jsonl`, `best.pt` và `last.pt` trong thư mục `--run-dir`. Dùng tên thư mục mới khi bắt đầu lại từ đầu.

## Đánh giá và dự đoán

Đánh giá trên toàn bộ tập test:

```powershell
python -m src.urbanchange evaluate --config configs/changeformer_levir_train.json --checkpoint results/changeformer_levir_run1/best.pt --split test --output results/changeformer_levir_run1_test
```

Dự đoán một cặp ảnh không cần nhãn:

```powershell
python -m src.urbanchange predict --config configs/changeformer_levir_train.json --checkpoint results/changeformer_levir_run1/best.pt --before data/LEVIR_CD/test/A/test_10.png --after data/LEVIR_CD/test/B/test_10.png --output results/predict_test_10
```

Kết quả gồm mặt nạ PNG, hình trực quan và thông tin suy luận; đánh giá có thêm `metrics.json` và `metrics.csv`. Với FCN, sử dụng `configs/fcn_levir_train.json` và checkpoint tương ứng. Đổi `--output` khi chạy lại.

## Demo cục bộ

```powershell
python -m src.urbanchange demo --config configs/changeformer_levir_train.json --checkpoint results/changeformer_levir_run1/best.pt --port 8501
```

Mở **http://127.0.0.1:8501**, chọn hai ảnh đã đồng đăng ký và checkpoint để xem mặt nạ, ảnh overlay và tải kết quả. Tỷ lệ hiển thị là tỷ lệ điểm ảnh được dự đoán thay đổi.

Dataset và checkpoint không đi kèm repository. Các lệnh suy luận sử dụng `best.pt` của lần huấn luyện tương ứng.

## Vẽ đồ thị

```powershell
python scripts/plot_history.py --history results/changeformer_levir_run1/history.jsonl
```

Đồ thị được lưu trong `figures/`. Các kết quả thực nghiệm chọn lọc trên GitHub được lưu trong `artifacts/`.

## Nguồn tham khảo

- **ChangeFormer:** [Mã nguồn chính thức](https://github.com/wgcban/ChangeFormer) · [Bài báo](https://arxiv.org/abs/2201.01293). Phần mã bên thứ ba giữ giấy phép tại [ChangeFormer/LICENSE](ChangeFormer/LICENSE).
- **LEVIR-CD:** [Trang dữ liệu](https://justchenhao.github.io/LEVIR/) · [Bài báo](https://www.mdpi.com/2072-4292/12/10/1662).
