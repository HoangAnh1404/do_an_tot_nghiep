# Đồ thị kết quả và tương quan — 2026-12-08

## Lệnh chạy trong terminal VS Code

```powershell
python scripts/plot_history.py --history results/changeformer_s2looking_small_label_seed2026/history.jsonl
```

Dùng env changeformer, tại D:\Code\do_an_tot_nghiep. Có thể thay --history bằng
log U-Net/LEVIR hoặc run khác. Mặc định cũ của script vẫn giữ nguyên lịch sử U-Net
S2Looking do người dùng chọn; vì vậy cần chỉ rõ --history cho run hiện tại.
Tùy chọn --output-dir chọn thư mục biểu đồ khác. Chạy lại lệnh để cập nhật.

## Đầu ra

Trong `figures/<tên_run>/`, mỗi hình có PNG300dpi và SVG:

| File | Nội dung |
|---|---|
| loss_curve | Train/val loss theo epoch, nhãn đúng loại CE/weighted CE/CE+Dice |
| metrics_curve | Precision, Recall, F1, IoU lớp thay đổi theo epoch; đánh dấu bestF1 |
| correlation_scatter | Val loss–F1 và Precision–Recall, màu thể hiện epoch |
| correlation_matrix | Hệ số Pearson giữa train loss, val loss và bốn chỉ số val |
| metrics_history.csv | Các giá trị theo epoch để mở bằng Excel hoặc xử lý tiếp |
| loss_history.csv | Bản CSV tương thích tên file cũ, có thêm cột chỉ số |
| correlation_matrix.csv | Giá trị tương quan đầy đủ, ô không xác định để trống |
| loss_curve.json | Nguồn log, scope, IDs, best/last epoch, loại loss và dữ liệu tương quan |

Scatter Precision–Recall là các checkpoint qua epoch, **không phải PR curve theo
ngưỡng của một checkpoint**. Không tạo ROC/AUC từ history vì log không chứa xác
suất từng pixel để tính đúng các đường đó.

## Cách đọc và giới hạn

Pearson nằm trong[-1,1]: dương là cùng chiều, âm là ngược chiều. Đó là thống kê
mô tả trong chính run này; các epoch phụ thuộc nhau và cùng thay đổi theo quá
trình học, không phải các thí nghiệm độc lập. Không tính p-value hoặc suy ra rằng
thay đổi một chỉ số sẽ gây thay đổi chỉ số khác. P/R/F1/IoU còn được tính từ cùng
confusion counts; riêng IoU=F1/(2-F1) trong bài toán binary, nên tương quan rất cao
giữa chúng là điều dự kiến về mặt toán học.

Ít hơn2epoch hoặc cột hằng số: tương quan không xác định, hiển thị N/A, không
thay bằng0. Script không làm mượt, không nội suy epoch chưa có, không khôi phục
batch loss bị thiếu. Train loss là mean đã ghi trong record; nếu record là phần
cuối của một epoch được resume, không tự coi đó là mean đầy đủ của epoch.

Đọc một snapshot log; bỏ record next_batch!=0 và dòng cuối đang ghi dở. JSON lỗi
ở giữa file gây lỗi rõ ràng. Epoch hoàn tất bị ghi lại nhiều lần thì lấy record
hoàn tất mới nhất, ghi số duplicate trong metadata. Không gộp các scope, số lượng,
IDs validation hoặc dataset khác nhau trong cùng một đồ thị. Không sửa nguồn log.

## Kết quả thực tế đã xuất

Run `changeformer_s2looking_small_label_seed2026`: snapshot78epoch hoàn tất,
full_val100ảnh; bestF1=0.3788504793 ở epoch75. Kết quả thuộc val của S2Looking_small,
không phải test hoặc500ảnh val S2Looking đầy đủ. Tại snapshot này:

- r(val_loss,F1)=-0.5574781646.
- r(Precision,Recall)=-0.4795951812.
- r(train_loss,val_loss)=0.5538994892.

Tất cả tính từ các record thật, không có smoothing, partial/duplicate bằng0.
Kiểm thử TDD bao gồm parser log đang ghi, duplicate, scope/ID khác nhau, Pearson
±1 và cột hằng số0.1, xuất CLI PNG/SVG/CSV/JSON. Log4tests:
`results/plot_history_checks_20261208.log`. Reviewer độc lập không có lỗi quan
trọng; đã bổ sung đối chiếu ID validation theo gợi ý review. Không train/infer
lại hoặc thay cấu hình/trọng số trong tác vụ vẽ này.
