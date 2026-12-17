# So sánh định tính ChangeFormerV6 và FCN–ResNet-50

`src/urbanchange/inference.py` chứa logic suy luận patch/ghép ảnh. Entrypoint
để có cả nhãn thật và metrics là `python -m src.urbanchange evaluate`.
`predict` phục vụ cặp ảnh không có nhãn. Hai lệnh cùng sử dụng tiền xử lý,
mô hình và cấu hình được nạp từ checkpoint của thí nghiệm.

## 1. Xuất kết quả của hai mô hình

Sau khi kết thúc huấn luyện và cố định cấu hình bằng validation, chạy trong
PowerShell tại `D:\Code\do_an_tot_nghiep`, môi trường conda `changeformer`:

```powershell
$cfRun = 'results/changeformer_levir_seed2026_labels_fixed'
$fcnRun = 'results/fcn_resnet50_levir_seed2026'
python -m src.urbanchange evaluate --config "$cfRun/config.json" --checkpoint "$cfRun/best.pt" --split test --output results/changeformer_levir_labels_fixed_test
python -m src.urbanchange evaluate --config "$fcnRun/config.json" --checkpoint "$fcnRun/best.pt" --split test --output results/fcn_resnet50_levir_test
```

Đây là lệnh chuẩn bị cho toàn bộ 128 cặp test; chưa được chạy trong tác vụ
tạo công cụ này. Ví dụ dùng run ChangeFormer đã chọn khi viết dự thảo 5.1.
Workspace còn có `results/changeformer_levir`, cũng đã hoàn thành 100 epoch;
nếu chọn run đó, thay `$cfRun` và giữ nhất quán checkpoint, bảng số liệu,
đồ thị và ảnh minh họa của cùng một thí nghiệm.

Mỗi thư mục đánh giá gồm:

- `predictions/<id>.png`: mask 0/255, đúng kích thước ảnh gốc, cho mọi cặp đã đánh giá.
- `figures/<id>.png`: ảnh trước/sau, GT, dự đoán, overlay và lỗi cho một số cặp.
- `errors/<id>.png`: TP/FP/FN/TN có chú giải trong hình tổng hợp.
- `metrics.json`, `metrics.csv`, `weight_load.json`, `inference_config.json`.

`save_limit` mặc định giới hạn số hình minh họa riêng từng mô hình, không
giới hạn số mask trong `predictions/`. Chọn `--output` khác nếu thư mục đã có
dữ liệu. Khi chỉ kiểm tra một số ảnh val, thêm `--limit 4 --split val` vào cả
hai lệnh và dùng thư mục đầu ra khác; bốn ID đầu theo thứ tự từ điển hiện là
`val_1 val_10 val_11 val_12`. Ghi rõ đây là subset validation.

## 2. Ghép hình như bài báo

```powershell
python scripts/compare_predictions.py --changeformer-results results/changeformer_levir_labels_fixed_test --fcn-results results/fcn_resnet50_levir_test --ids test_1 test_10 test_100 test_101 --error-maps --output-dir figures/levir_qualitative_test
```

Mỗi hàng là cùng một cặp ảnh; năm cột lần lượt là Before, After, Ground truth,
ChangeFormerV6 và FCN-ResNet50. Trắng là thay đổi, đen là không thay đổi.
Các ID trong lệnh là ví dụ; có thể thay bằng ID đã được cả hai mô hình đánh giá.
Nên minh họa 4–6 trường hợp gồm kết quả tốt và các lỗi như bỏ sót công trình
nhỏ, báo nhầm hoặc sai lệch đường biên. Bảng định lượng cuối cùng vẫn tính
trên toàn bộ tập test, độc lập với số ảnh được chọn để minh họa.

Các tệp xuất trong `figures/levir_qualitative_test`:

- `comparison.png/.svg/.pdf`: ảnh ghép năm cột.
- `comparison_errors.png/.svg/.pdf`: so sánh lỗi; TP xanh lá, FP đỏ, FN xanh dương, TN đen.
- `comparison.json`: ID, split, nguồn PNG, SHA-256, checkpoint, ngưỡng và điều kiện suy luận.

## 3. Khoanh vùng và phóng to

Thêm đối số sau vào lệnh ghép hình, dùng một thư mục đầu ra mới:

```text
--roi test_1 256 256 256 256
```

Thứ tự là `ID x y width height`, tọa độ pixel gốc bắt đầu từ 0. Ví dụ trên
chỉ minh họa cú pháp; cần chọn vùng thực sự cần phân tích trong ảnh. Có thể
lặp `--roi` cho nhiều ID, mỗi ID một vùng. Hình tổng quan khoanh cùng vùng
đỏ trên cả năm cột; `comparison_zoom.png/.svg/.pdf` phóng to các vùng đã
chọn với cùng tọa độ. Khung đỏ chỉ đánh dấu vùng xem chi tiết. Bản đồ lỗi
riêng không vẽ khung đỏ để giữ rõ ý nghĩa màu FP.

Mask được hiển thị bằng nearest-neighbor; không sửa mask gốc hoặc nội suy
nhãn thành giá trị trung gian. Công cụ ghép chỉ đọc PNG/JSON, không nạp
checkpoint, không import Torch và không sử dụng GPU.

## Phạm vi đã kiểm chứng

Đã chạy công cụ với hai bộ mask smoke cũ trên `val_1`, tạo ảnh ghép, zoom và
bản đồ lỗi. Tất cả hình có nhãn `SMOKE CHECKPOINTS - TECHNICAL PREVIEW ONLY`;
đây không phải kết quả của FCN đang huấn luyện. Bản xem thử nằm trong
`results/qualitative_tool_smoke_check_final`.

Kiểm tra hữu hạn bằng đầu vào tạm còn xác nhận: giải mã GT gần trắng,
từ chối split khác nhau, kích thước mask lệch, dự đoán không nhị phân,
ROI ngoài ảnh và ghi đè thư mục; các PNG/SVG/PDF hợp lệ, nguồn không bị sửa,
không import Torch trong khi render. Kết quả ở
`results/qualitative_tool_checks.json`. Chưa chạy lại inference từ checkpoint
FCN đang train và chưa đánh giá toàn bộ test trong tác vụ này.
