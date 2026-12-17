# Chọn ngưỡng và giảm báo nhầm — 2026-11-23

## Phạm vi thay đổi

Theo hướng đã được chấp thuận: xem FP/FN, quét ngưỡng từ best.pt trên val,
chuẩn bị thí nghiệm riêng CE [1,2]. Không sửa dữ liệu hoặc checkpoint cũ;
không tự khởi chạy huấn luyện dài, full val hoặc test.

`src/urbanchange/inference.py` nay ghép p(change) FP32 về độ phân giải gốc.
`predict_pair` và evaluate áp dụng `p(change) > threshold`; mặc định0.5,
bằng ngưỡng là lớp0. Mask xuất vẫn0/255, tensor nhãn0/1. Padding không đi vào
probability map, thống kê hay bản đồ lỗi. AMP inference gặp logits không hữu hạn
thử lại patch bằng FP32; nếu vẫn lỗi thì dừng, không xuất mask từ NaN.

`src/urbanchange/thresholds.py` dùng histogram vị trí xác suất so với dãy ngưỡng
để cộng TP/FP/FN/TN toàn tập. Không giữ xác suất toàn dataset trên RAM/SSD;
mỗi ảnh suy luận một lần để quét tất cả ngưỡng. Chỉ các ảnh nhiều FP nhất
(giới hạn eval.save_limit) được suy luận lại để xuất hình so sánh0.5/ngưỡng chọn.

Chọn F1 lớp1 toàn tập lớn nhất. Nếu bằng nhau: gần0.5 hơn, rồi ngưỡng nhỏ hơn.
Lưới mặc định0.05,0.10,...,0.95; có thể chỉ định `--thresholds .5 .6 .7 .8 .9`.
Không ép ngưỡng tăng: F1 phản ánh cả precision và recall. Threshold là tham số
quyết định sau huấn luyện, không thay loss/checkpoint hay best validation F1 cũ.

## Vận hành trong PowerShell

Tại `D:\Code\do_an_tot_nghiep`, môi trường changeformer:

```powershell
conda activate D:\Code\envs\changeformer
python -m src.urbanchange tune-threshold --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --output results/changeformer_improved_threshold_fullval
```

Lệnh trên chạy toàn bộ500ảnh val, cần chủ động chạy khi sẵn sàng. Chạy sau khi
checkpoint đã ổn định. Với `--limit 3`, phải chọn output khác; kết quả chỉ là
selected_val_subset và không được dùng như ngưỡng đã chốt.

Output gồm:

- `threshold.json`: ngưỡng, baseline/selected metrics, split/scope, IDs, mean/std,
  patch size, SHA256 checkpoint, điều kiện tie và finalized.
- `threshold_metrics.csv`, `threshold_curve.png`: chỉ số toàn tập theo ngưỡng.
- `per_pair_metrics.csv`, `worst_fp.csv`: chi tiết từng ảnh và xếp theo số FP.
- `baseline/`, `selected/`: prediction PNG0/255, hình6panel và `errors/` PNG
  đầy đủ độ phân giải. TP xanh lá, FP đỏ, FN xanh dương, TN đen.
- `weight_load.json`, `inference_config.json`: nguồn trọng số và tiền xử lý.

Áp dụng ngưỡng đã chốt trên val:

```powershell
python -m src.urbanchange evaluate --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --split val --threshold-file results/changeformer_improved_threshold_fullval/threshold.json --output results/changeformer_improved_calibrated_val
python -m src.urbanchange predict --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --threshold-file results/changeformer_improved_threshold_fullval/threshold.json --before data/S2Looking/val/Image1/1001.png --after data/S2Looking/val/Image2/1001.png --output results/predict_calibrated_1001
python -m src.urbanchange demo --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --threshold-file results/changeformer_improved_threshold_fullval/threshold.json
```

Các output không được ghi đè; đổi tên thư mục cho lần chạy tiếp theo. Demo dùng
cùng hàm suy luận và hiển thị ngưỡng trong kết quả. Có thể đặt eval.threshold hoặc
eval.threshold_file trong JSON; `--threshold` ghi đè và bỏ file ngưỡng trong config.
File ngưỡng phải finalized từ full val, đúng SHA256 checkpoint, mean/std và patch
size, có số lượng/IDs nhất quán. File từ subset, checkpoint khác hoặc preprocessing
khác bị từ chối. Áp dụng artifact luôn dùng FP32 như lúc calibration.

Khi đánh giá test sau khi chốt mọi lựa chọn, dùng `evaluate --split test` với
đúng checkpoint và cùng `--threshold-file`; không quét lại ngưỡng theo test.
Baseline0.5 của báo cáo calibration được tính FP32, có thể khác nhẹ lịch sử AMP;
so sánh ngưỡng trong cùng báo cáo để tránh lẫn khác biệt về precision tính toán.

## Thí nghiệm CE [1,2]

```powershell
python src/urbanchange/train.py --config configs/changeformer_precision_ce2.json
```

Chỉ thay class_weights [1,4] thành [1,2] và đường dẫn output so với config
improved. Crop p=0.5, Dice1, LR1e-4, batch1, seed2026, split và100epoch giữ nguyên.
Khởi tạo từ LEVIR như run improved, optimizer mới. Output:
`results/changeformer_precision_ce2_seed2026`. Không dùng resume của run [1,4].
Sau khi có kết quả, chọn checkpoint bằng val F1 tại ngưỡng0.5 như các run khác,
rồi có thể calibration val cho từng checkpoint để so sánh thêm, trình bày riêng
F1 mặc định và F1 sau calibration. Chưa chạy thí nghiệm dài CE2 trong phiên này.

## Kiểm chứng thật và giới hạn

Đã chạy CLI trên ChangeFormerV6 thật, nạp strict373/373 entries từ best.pt của
run improved, SHA256 `384cf2f79adb2b09eaa59e4833bb469147fdca0206ba5dec199a878635e70a04`.
Scope: chỉ val1001,1016,1020, tổng3,145,728pixel; đã xuất curve và hình lỗi cho3ảnh.
Thư mục `results/threshold_preview_20261123_3pairs/`; console ở
`results/threshold_real_preview_console_20261123.log`.

Trên đúng tập con này: baseline0.5 có F1=0.3748295395; lưới chọn0.10 cho
F1=0.3863556945. Đây **không phải kết quả full val**, không chứng minh cải thiện
F1=0.4766 đã có hoặc rằng nên dùng0.10. Artifact có finalized=false và bị chặn
khi áp dụng như ngưỡng chính thức. Cần chạy full500ảnh để quyết định.

Các bài test kiểm tra histogram so với đếm trực tiếp ở ranh giới float32,
global F1, padding, invalid logits/probabilities, val-only, provisional artifact,
SHA/preprocessing/count mismatch, CLI, demo và CE2 chỉ đổi đúng một yếu tố.
Toàn bộ88tests đạt, gồm3testCUDA không skip. Log cuối:
`results/threshold_final_checks_20261123.log`. Reviewer độc lập không
phát hiện lỗi critical/important; đã bổ sung kiểm tra count/ID nhất quán theo
gợi ý hardening. Không có số liệu full val/test hoặc CE2 mới để công bố.
