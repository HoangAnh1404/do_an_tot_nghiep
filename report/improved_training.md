# Hướng thí nghiệm cải tiến ChangeFormer

Người dùng đã chấp thuận triển khai hướng mới sau baseline
`results/changeformer_s2looking_4/`: 100 epoch, random initialization,
best validation class-1 F1=0.421887 ở epoch 99. Không sửa baseline hoặc dữ
liệu gốc. Mọi checkpoint và thư mục kết quả của hướng mới được tách riêng.

## Phương pháp

Kiến trúc, split, mask OR, chuẩn hóa, patch 256, batch 1, workers 0,
AdamW 1e-4/weight_decay 0.01, seed 2026 và 100 epoch được giữ để so sánh.
Không dùng nhãn test để chọn trọng số lớp, cách crop hoặc checkpoint.

### Khởi tạo pretrained

Nạp toàn bộ ChangeFormerV6 từ
`ChangeFormer/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt`, strict 373/373
state entries, không cho partial. SHA256 đã kiểm chứng:

`db0dd783c3c3f27d02f55f24fa8199d2b2b47c422c7f7bd2e4d96e2fa65d69f2`

Đây là artifact có sẵn do người dùng cung cấp. Log/README kế bên chỉ ra
mục đích LEVIR; nguồn tải binary chưa được xác minh độc lập. Mỗi run lưu
`pretrained_load.json` và `initialization.json` với mapping/keycounts/hash.
Không đóng băng encoder; fine-tune tất cả các tham số có gradient từ loss cuối.
Không nạp optimizer/scheduler từ LEVIR khi bắt đầu thí nghiệm mới.

### Crop có thay đổi xen kẽ crop ngẫu nhiên

Trong từng lượt đọc train:

1. Xác suất 0.5 chọn nhánh có thay đổi, 0.5 chọn crop ngẫu nhiên gốc.
2. Nhánh có thay đổi chọn một pixel foreground từ nhãn hợp, rồi chọn crop
   chứa pixel đó. Thử tối đa 10 crop để đạt ít nhất 0.001 foreground fraction.
3. Nếu không thể đạt ngưỡng, giữ crop dương tốt nhất đã thử. Không vòng lặp vô hạn.
4. Ảnh không có foreground vẫn nằm trong cùng split và được lấy crop nền.

Mỗi cặp gốc vẫn xuất hiện một lần/epoch; không chuyển ảnh giữa split,
không lưu patch mới trên SSD, không bỏ mẫu nền. 50% là xác suất chọn nhánh,
không phải bảo đảm tỷ lệ patch dương trong cả epoch. Phần ngẫu nhiên vẫn
có thể chứa foreground. `change_fraction` tính trên pixel hợp lệ, loại padding.

Tất cả phép lật/xoay vẫn đồng bộ A/B/M/valid. Val/test giữ nguyên lưới
không chồng lấn phủ toàn ảnh. Khi xác suất=0, giữ nguyên hai lần gọi randint
của baseline, không tiêu thụ thêm RNG. Điều này hỗ trợ resume đúng run cũ.
Lịch sử ghi `train.crop_sampling`: số patch dương, tỷ lệ thay đổi trung bình,
và số lượt sử dụng từng nhánh.

### Loss

`loss.name=ce` dùng CrossEntropyLoss; có thể thêm class_weights.
`loss.name=ce_dice` dùng:

```text
L = ce_weight * weighted_CE + dice_weight * foreground_soft_Dice_loss
```

Khởi đầu class_weights=[1,4], ce_weight=1, dice_weight=1, smooth=1.
Các giá trị này là lựa chọn thí nghiệm, không phải thống kê suy từ val/test.

Với valid pixel i, weighted CE là:

```text
sum(w[y_i] * -log p_i[y_i]) / sum(w[y_i])
```

Dice chỉ tính lớp thay đổi từ softmax logits, không dùng argmax:

```text
Dice_loss = 1 - (2*sum(p_i*y_i)+smooth) / (sum(p_i)+sum(y_i)+smooth)
```

Không đưa padding vào tử/mẫu số. Softmax và các phép giảm Dice dùng FP32
khi AMP bật. Empty-foreground vẫn có CE và Dice hữu hạn để phạt false positives.

Training loss là trung bình objective theo các batch đã đọc. Validation
cộng đủ thống kê trên pixel hợp lệ rồi tính weighted CE/Dice toàn tập,
không lấy trung bình Dice từng batch. Các trường:

- `val.loss`: objective đang cấu hình.
- `val.ce_loss`: CE thuần không trọng số để tham khảo giữa các recipe.
- `val.weighted_ce_loss`, `val.dice_loss`, `val.loss_name`: thành phần/nguồn loss.

Không so trực tiếp trị số CE baseline với tổng CE+Dice như cùng một hàm.
`best.pt` vẫn chỉ chọn theo class-1 micro F1 trên toàn val. Metrics và quy
ước mẫu số 0 giữ nguyên. Không thêm auxiliary loss.

## Các cấu hình so sánh

| Cấu hình | Khởi tạo | Crop train | Loss |
| --- | --- | --- | --- |
| changeformer_baseline.json | Random | Uniform | CE |
| changeformer_pretrained.json | LEVIR | Uniform | CE |
| changeformer_pretrained_sampling.json | LEVIR | Mixed positive/uniform | CE |
| changeformer_pretrained_weighted_ce.json | LEVIR | Mixed | Weighted CE |
| changeformer_improved.json | LEVIR | Mixed | Weighted CE+Dice |

Mỗi cấu hình có run_dir/checkpoint riêng; ngân sách và seed giống nhau.
Đây là thứ tự ablation, mỗi bước thêm một yếu tố để biết hiệu quả từ đâu.
Baseline cũ đã có kết quả nhưng vẫn cần ghi rõ điều kiện/phần mềm khi so
sánh với các run mới. Không coi smoke 10 updates là thí nghiệm chất lượng.

## Lệnh PowerShell / terminal VS Code

Từ workspace, kích hoạt `D:\Code\envs\changeformer`.
Kiểm tra hữu hạn:

```powershell
python src/urbanchange/train.py --config configs/smoke_improved.json --run-dir results/smoke_improved_repeat
```

Entrypoint mặc định nay là cấu hình cải tiến, không khởi tạo random:

```powershell
python src/urbanchange/train.py
```

Hoặc chọn rõ config:

```powershell
python src/urbanchange/train.py --config configs/changeformer_improved.json
python src/urbanchange/train.py --config configs/changeformer_improved.json --resume results/changeformer_improved_seed2026/last.pt
```

Khi thư mục đã chứa file, chọn tên run mới hoặc resume đúng run. Đổi
loss/crop/pretrained để mở thí nghiệm mới, không dùng --resume của baseline.
Các lệnh cho ablation chỉ đổi tên file config trong danh sách trên.

Đánh giá ảnh val và demo bằng checkpoint mới sau khi đã train:

```powershell
python -m src.urbanchange evaluate --config configs/changeformer_improved.json --limit 3 --output results/improved_val_preview
python -m src.urbanchange demo --config configs/changeformer_improved.json --port 8501
python scripts/plot_history.py --history results/changeformer_improved_seed2026/history.jsonl
```

Chỉ đánh giá test cuối sau khi khóa lựa chọn trên val. Không tự chạy full
training, full val/test hoặc các ablation dài trong phiên triển khai này.

## Kiểm chứng

Tham khảo `improved_training_plan.md` và `improved_training_verification.md`.
Bộ kiểm thử bao phủ CE/Dice theo tay, padding, lớp dương rỗng, gradient,
weighted reduction, streaming loss, sparse-positive crop, empty-pair fallback,
val RNG và resume stochastic với objective mới. Kết quả smoke là kiểm chứng
logic/kỹ thuật, chưa chứng minh F1 tăng.
