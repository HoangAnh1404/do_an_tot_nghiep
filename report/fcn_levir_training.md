# FCN–ResNet-50 Early Fusion trên LEVIR-CD

## Kiến trúc và nguồn mô hình

Baseline có tên cấu hình `fcn_resnet50_ef`. Hai ảnh RGB trước/sau được nối theo
chiều kênh thành tensor `[B, 6, H, W]`. Mô hình dựa trên
`torchvision.models.segmentation.fcn_resnet50` của torchvision 0.11.2 đang có
trong môi trường dự án. Adapter trả trực tiếp đầu ra `out`, là logits
`[B, 2, H, W]`; không áp dụng softmax trước cross-entropy.

FCN sử dụng ResNet-50 giãn cách với output stride 8. Đầu phân loại gồm tích chập
3×3 từ 2.048 xuống 512 kênh, BatchNorm, ReLU, Dropout 0,1 và tích chập 1×1
từ 512 xuống 2 kênh. Logits được nội suy bilinear về kích thước đầu vào,
`align_corners=False`. Không tạo nhánh phân loại phụ (`aux_loss=False`).

Lớp tích chập đầu tiên được thay từ 3 kênh thành 6 kênh, giữ kernel 7×7,
stride 2, padding 3 và không bias. Trọng số lớp mới khởi tạo bằng Kaiming normal,
`mode="fan_out"`, `nonlinearity="relu"`. Cả mô hình được khởi tạo ngẫu nhiên;
khởi tạo torchvision đặt rõ `pretrained=False` và `pretrained_backbone=False`
để không sử dụng hoặc tự tải trọng số COCO/ImageNet.

Bản triển khai 6 kênh/2 lớp/không head phụ đã được kiểm tra có
**32.956.674 tham số**.

Khi viết bài, dùng tên **FCN–ResNet-50 Early Fusion** để mô tả chính xác bản
triển khai. Đây là biến thể FCN dùng ResNet-50 và đầu vào hai thời điểm;
không phải bản tái lập FCN-8s dùng VGG của bài báo gốc. Nguyên lý FCN được
trình bày trong [Long, Shelhamer và Darrell, *Fully Convolutional Networks for
Semantic Segmentation*, CVPR 2015](https://arxiv.org/abs/1411.4038).
API nền được mô tả trong [tài liệu torchvision 0.11 về
FCN](https://docs.pytorch.org/vision/0.11/models.html#fully-convolutional-networks).

## Điều kiện so sánh

`configs/fcn_levir_train.json` giữ cùng quy trình với U-Net và ChangeFormer
khởi tạo ngẫu nhiên trên LEVIR-CD:

| Thành phần | Thiết lập |
|---|---|
| Dữ liệu | `data/LEVIR_CD/{train,val,test}/{A,B,label}` |
| Split gốc | Train 445, validation 64, test 128 cặp ảnh |
| Nhãn | Nhị phân 0/1; nhãn single-mask dùng chung decoder hiện có |
| Crop train | Một crop ngẫu nhiên 256×256 mỗi cặp mỗi epoch; augmentation đồng bộ |
| Validation/test | Lưới patch cố định không chồng lấn; chỉ tính pixel ảnh gốc |
| Chuẩn hóa | Mean và std đều `[0.5, 0.5, 0.5]` |
| Batch / accumulation / workers | 1 / 1 / 0 |
| Hàm mất mát | Cross-entropy không trọng số tại đầu ra cuối |
| Optimizer | AdamW, learning rate `1e-4`, weight decay `0.01` |
| Lịch learning rate / số epoch | Cosine / 100 |
| AMP / seed | Bật trên CUDA / 2026 |
| Chọn checkpoint | F1 lớp thay đổi trên toàn bộ validation |
| Ngưỡng dự đoán | `p(change) > 0.5` |
| Khởi tạo / pretrained | Ngẫu nhiên / không dùng |

FCN giữ BatchNorm của torchvision, trong khi baseline U-Net của dự án dùng
GroupNorm. Đây là so sánh ba bản triển khai hoàn chỉnh dưới quy trình chung;
không quy toàn bộ chênh lệch kết quả cho riêng Transformer, tích chập hoặc
chuẩn hóa. Một bộ siêu tham số chung chưa chứng minh từng mô hình đã được
tối ưu tốt nhất. Nếu thử pretrained hoặc thay BatchNorm, tạo thí nghiệm riêng
và ghi rõ thay đổi thay vì ghép kết quả vào baseline ngẫu nhiên.

## Các lệnh PowerShell

Chạy từ terminal VS Code tại thư mục gốc dự án:

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
```

Kiểm tra một batch và smoke hữu hạn:

```powershell
python -m src.urbanchange batch --config configs/fcn_levir_smoke.json --split train
python src/urbanchange/train.py --config configs/fcn_levir_smoke.json
```

Smoke chọn 12 cặp train thật và một cặp validation, giới hạn 10 lần cập nhật
optimizer thành công. Kết quả riêng ở `results/smoke_fcn_levir`. Đây là kiểm
chứng forward/loss/backward/cập nhật/checkpoint, không phải kết quả chất lượng
để đưa vào bảng so sánh của bài báo. Cấu hình smoke CUDA chỉ chạy khi GPU và
bộ nhớ hệ thống đủ khả dụng; không chạy song song với lượt train dài đang có.

Có cấu hình kiểm chứng CPU riêng `configs/fcn_levir_smoke_cpu.json`, giữ
patch 256×256, 12 cặp train và một cặp validation, dùng hai CPU thread,
`device="cpu"`, `amp=false`, kết quả ở `results/smoke_fcn_levir_cpu`. Khi máy
đang huấn luyện GPU, có thể cô lập GPU khỏi tiến trình smoke CPU như sau;
biến môi trường được khôi phục sau lệnh:

```powershell
$fcnPreviousCudaDevices = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    python src/urbanchange/train.py --config configs/fcn_levir_smoke_cpu.json
} finally {
    $env:CUDA_VISIBLE_DEVICES = $fcnPreviousCudaDevices
}
```

Tiến trình CPU vẫn tiêu thụ RAM và bộ nhớ commit Windows; chỉ chạy khi tài
nguyên hệ thống còn đủ. Smoke CPU không xác nhận khả năng chạy AMP/CUDA.

Huấn luyện đầy đủ, chỉ tự chạy khi sẵn sàng:

```powershell
python src/urbanchange/train.py --config configs/fcn_levir_train.json
```

Thư mục kết quả mặc định là `results/fcn_resnet50_levir_seed2026`. Thư mục đã
có dữ liệu bị từ chối để tránh ghi đè. Bắt đầu một thí nghiệm mới bằng tên khác:

```powershell
python src/urbanchange/train.py --config configs/fcn_levir_train.json --run-dir results/fcn_resnet50_levir_seed2026_run2
```

Resume đúng cấu hình đã lưu và checkpoint của cùng thí nghiệm:

```powershell
python src/urbanchange/train.py --config results/fcn_resnet50_levir_seed2026/config.json --resume results/fcn_resnet50_levir_seed2026/last.pt
```

Nếu đã đổi `run_dir`, thay toàn bộ đường dẫn cấu hình/checkpoint theo thư mục
run mới. Resume giữ optimizer, scheduler, GradScaler, epoch/step, RNG và best
validation F1 qua cơ chế checkpoint dùng chung. Pretrained dùng để bắt đầu
thí nghiệm khác, không thay thế resume.

Đánh giá validation và đánh giá test cuối cùng bằng `best.pt`:

```powershell
python -m src.urbanchange evaluate --config configs/fcn_levir_train.json --checkpoint results/fcn_resnet50_levir_seed2026/best.pt --split val --output results/fcn_resnet50_levir_val
python -m src.urbanchange evaluate --config configs/fcn_levir_train.json --checkpoint results/fcn_resnet50_levir_seed2026/best.pt --split test --output results/fcn_resnet50_levir_test
```

Chỉ đánh giá test sau khi chốt cấu hình bằng validation. Evaluator cộng
TP/FP/FN/TN trên toàn bộ pixel hợp lệ rồi mới tính Precision, Recall, F1 và IoU
lớp thay đổi. `metrics.json`, CSV, mask, overlay và bản đồ lỗi dùng cùng cơ chế
với hai baseline trước. Không dùng `--limit` khi báo cáo kết quả toàn bộ split.
Chọn `--output` mới nếu thư mục trước đã có dữ liệu.

Dự đoán một cặp ảnh không cần nhãn:

```powershell
python -m src.urbanchange predict --config configs/fcn_levir_train.json --checkpoint results/fcn_resnet50_levir_seed2026/best.pt --before data/LEVIR_CD/val/A/val_1.png --after data/LEVIR_CD/val/B/val_1.png --output results/fcn_resnet50_levir_prediction_val_1
```

Demo và biểu đồ từ log đã ghi:

```powershell
python -m src.urbanchange demo --config configs/fcn_levir_train.json --checkpoint results/fcn_resnet50_levir_seed2026/best.pt --port 8501
python scripts/plot_history.py --history results/fcn_resnet50_levir_seed2026/history.jsonl
```

Demo mở tại `http://127.0.0.1:8501`, sử dụng chung module suy luận/ghép patch.
Hai ảnh cần cùng kích thước và đã căn chỉnh. Tỷ lệ thay đổi là tỷ lệ pixel
được dự đoán thuộc lớp 1, không phải diện tích thực hoặc điểm chất lượng.
Biểu đồ nằm tại `figures/fcn_resnet50_levir_seed2026`; chỉ vẽ từ epoch đã ghi.
Lệnh vẽ Hình 5.1 hai mô hình trước vẫn giữ nguyên phạm vi ChangeFormer/U-Net.

## Phạm vi kiểm chứng triển khai

**Đã đạt bốn kiểm thử FCN trên CPU.** Log:
`results/fcn_contract_checks.log`. Các kiểm thử kiểm tra config/factory,
điều kiện train dùng chung, FCN thật của torchvision với stem 6 kênh, không
có head phụ, đầu ra logits 2 kênh, backward và gradient hữu hạn cho cả hai
nửa thời gian của stem. Đầu ra adapter khớp chính xác `out` của FCN nền ở
chế độ evaluation; state dictionary được nạp lại strict, khôi phục dự đoán
tham chiếu. Các cặp ảnh không khớp và cấu hình lớp/kích thước patch sai bị
từ chối. Đây là contract test với đầu vào tổng hợp 32×32, chưa phải đo chất
lượng trên LEVIR-CD hoặc kiểm chứng CUDA.

Sau khi bổ sung kiểm thử không phụ thuộc thư mục thí nghiệm của người dùng
và chặn cả hai nguồn pretrained bất kể bộ nhớ cache, toàn bộ bộ kiểm thử
được chạy lại trên CPU: **111 kiểm thử được phát hiện, 108 đạt, 3 bỏ qua vì
cần CUDA**, không có lỗi. Log `results/fcn_full_tests.log` ghi thời gian
12,584 giây của lần chạy bộ kiểm thử; đây không phải thời gian huấn luyện
hay suy luận mô hình.

**Smoke CPU đã hoàn thành 10 cập nhật trên LEVIR-CD.** Tiến trình dùng
`configs/fcn_levir_smoke_cpu.json`, GPU bị ẩn bằng `CUDA_VISIBLE_DEVICES=-1`.
Log tiến trình: `results/fcn_cpu_smoke_console.log`. Đã lưu checkpoint best
và last sau validation một cặp ảnh gốc. Tập train chọn 12 cặp, trong lượt
giới hạn thực tế đã đọc 10 batch và thực hiện 10 cập nhật. Patch train là
256×256; validation `val_1` dùng đủ 16 patch và 1.048.576 pixel gốc.

`results/smoke_fcn_levir_cpu/verification_initial.json` xác nhận trọng số và
trạng thái optimizer đều hữu hạn, optimizer có 164 bộ trạng thái tham số,
trọng số stem đã thay đổi so với khởi tạo ngẫu nhiên cùng seed. Scheduler
chưa tăng epoch vì lượt smoke dừng giữa epoch đầu; đây là hành vi dự kiến.

**Resume CPU đã đạt**, tiếp tục đúng từ 10 lên 11 cập nhật bằng checkpoint
đã lưu. Log `results/fcn_cpu_resume_console.log`. Sau resume, `global_step=11`,
`next_batch=11`, `epoch=0`, phù hợp với việc chưa đọc đủ 12 batch của epoch
đầu. Báo cáo tổng hợp của lượt kiểm chứng:
[verification.json](../results/smoke_fcn_levir_cpu/verification.json).

**Đánh giá và suy luận độc lập trên CPU đã đạt** với checkpoint smoke đã lưu:

| Phép kiểm chứng | Kết quả đã chạy |
|---|---|
| Nạp trọng số qua loader dùng chung | Strict: 326 entries được nạp; thiếu/dư/sai shape đều bằng 0 |
| Đánh giá ảnh gốc `val_1` | Mask 1.024×1.024, đủ 1.048.576 pixel; confusion counts khớp lượt validation của trainer |
| Dự đoán không dùng nhãn | Mask 1.024×1.024 khớp hoàn toàn mask của evaluator |
| Backend demo với crop ảnh thật | Ảnh 95×63 được padding thành patch 256×256 để chạy model; mask xuất trở lại 95×63 |
| Kiểm tra đầu ra demo | Đúng 5.985 pixel, mask chỉ có 0/255, tỷ lệ pixel thay đổi khớp mask xuất |

Artifact đánh giá nằm ở `results/smoke_fcn_levir_cpu_inference`, dự đoán ở
`results/smoke_fcn_levir_cpu_prediction`, mask demo ở
`results/smoke_fcn_levir_cpu/demo_mask_95x63.png`. Log độc lập tương ứng là
`results/fcn_cpu_inference_console.log` và
`results/fcn_cpu_prediction_console.log`. Backend demo được gọi bằng hàm
`infer_request` với checkpoint và ảnh thật; chưa kiểm thử giao diện bằng
trình duyệt trong phiên này.

Các kết quả trên xác nhận đường đi kỹ thuật của FCN thật trên CPU, không
phải kết quả chất lượng baseline sau 100 epoch. Phạm vi đánh giá là một ảnh
validation, không phải toàn bộ 64 ảnh val hoặc 128 ảnh test. Không suy ra
thời gian chạy hoặc VRAM của FCN trên GPU từ kiểm chứng CPU này.

Tại kiểm tra tài nguyên đầu phiên, GPU đang được tiến trình khác dùng khoảng
2.971 MiB và bộ nhớ commit Windows khả dụng khoảng 1,8 GiB, gây trở ngại cho
việc bắt đầu kiểm thử. Sau khi người dùng giải phóng RAM, contract test CPU
và toàn bộ kiểm chứng CPU hữu hạn nêu trên đã hoàn thành. Chưa chạy smoke
GPU/AMP FCN khi GPU còn được dùng bởi lượt train khác; các lệnh train CUDA,
100 epoch, đánh giá đầy đủ validation/test và demo giao diện đã được chuẩn
bị để người dùng chạy sau. Không dừng tiến trình huấn luyện đang có, không
thay môi trường PyTorch/CUDA, không tự khởi chạy 100 epoch hoặc đánh giá
đầy đủ tập test trong phiên triển khai.
