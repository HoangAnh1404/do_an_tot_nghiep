# U-Net Early Fusion trên LEVIR-CD — 2026-12-03

## Thiết lập và kế hoạch kiểm chứng

Dùng U-Net hiện có trong src/urbanchange/unet.py, không sửa kiến trúc hoặc trainer.
Nối A/B RGB thành6kênh, encoder widths32/64/128/256/512, GroupNorm, decoder nội suy
bilinear và skip concatenation; đầu ra2logits. Khởi tạo ngẫu nhiên, không pretrained.
Đây là baseline U-Net Early Fusion của dự án, không phải adapter ChangeFormer.

Config mới `configs/unet_levir_train.json`. Giữ data/loss/train hyperparameters
giống run ChangeFormer đã thực hiện ở results/changeformer_levir_seed2026_labels_fixed:
LEVIR445/64/128, crop256, batch1, workers0, CE không trọng số, AdamW1e-4/wd0.01,
cosine100epoch, seed2026, AMP, mean/std0.5, random crop/augmentation đồng bộ.
Mask single grayscale giải mã>=128, mask0/1 giữ nguyên. Val/test full grid và
best theo F1 lớp1 ở ngưỡng0.5. Không dùng ngưỡng đã chọn cho checkpoint khác.

- [x] Kiểm tra config hợp lệ và đối chiếu data/loss/train với run ChangeFormer.
- [x] Chạy kiểm thử sẵn có; GPU smoke10updates, resume1update, independent inference.
- [x] Ghi kết quả kỹ thuật và bàn giao lệnh train dài; không tự chạy100epoch/test.

## PowerShell tại thư mục gốc dự án

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
python src/urbanchange/train.py --config configs/unet_levir_train.json
```

Output riêng: `results/unet_levir_seed2026`. Mỗi epoch445batch train,1024patch val.
Trainer dùng chung nên vẫn gọi train.py; `--config` chọn U-Net, không phải
ChangeFormer. Chạy train.py không tham số vẫn dùng cấu hình S2 mặc định cũ.

Resume từ last.pt của đúng run:

```powershell
python src/urbanchange/train.py --config results/unet_levir_seed2026/config.json --resume results/unet_levir_seed2026/last.pt
```

Vẽ loss, đánh giá val và chạy demo khi đã có checkpoint:

```powershell
python scripts/plot_history.py --history results/unet_levir_seed2026/history.jsonl
python -m src.urbanchange evaluate --config configs/unet_levir_train.json --checkpoint results/unet_levir_seed2026/best.pt --split val --output results/unet_levir_evaluation_val
python -m src.urbanchange demo --config configs/unet_levir_train.json --checkpoint results/unet_levir_seed2026/best.pt
```

Sau khi chốt cấu hình mới đánh giá test bằng cùng lệnh evaluate với --split test
và output mới. Chỉ calibration trên val nếu cần; giữ riêng kết quả0.5 và kết quả
sau calibration. Run/output cũ không bị ghi đè. Nếu muốn bắt đầu thí nghiệm khác,
dùng `--run-dir results/unet_levir_seed2026_run2`, và chỉ đúng checkpoint khi eval.

## Lưu ý so sánh

Run ChangeFormer đã lưu100epoch/44483optimizer updates, best val class1 F1
0.8277753687 tại thời điểm khảo sát. Đây là số trên validation, không phải test.
Hai kiến trúc khác nhau về cấu trúc/normalization/số tham số; cùng seed không
có nghĩa có cùng trọng số ban đầu hoặc cùng số AMP-overflow. Không hứa U-Net
sẽ đạt cao hơn. Thí nghiệm U-Net100epoch chưa được agent khởi chạy.

## Kết quả kiểm chứng kỹ thuật

15tests liên quan U-Net/model contract/training/checkpoint/resume/nhãn LEVIR đều
đạt. Log: `results/unet_levir_checks_20261203.log`. Config đã được normalize và
assert data/loss/train giống config đã lưu của ChangeFormer, trừ run_dir.

Smoke GPU thật trên RTX3050Ti: U-Net base32 có7,850,498tham số;12cặp train được
chọn, val chỉ val_1. Hoàn thành10updates/10batches trong lượt giới hạn, CE trung
bình0.4563640, val CE0.3010945, peak CUDA allocated341276672bytes. Lưu best/last
và resume đúng thêm1update thành11. Không phải lượt100epoch.

Đã nạp last.pt11updates bằng evaluator độc lập, ghép16patch thành mask1024x1024,
đếm đúng1,048,576pixel, mask chỉ0/255. Trọng số và optimizer hữu hạn, đầu vào6kênh,
đầu ra2kênh được assert trực tiếp. F1 trên1ảnh val của smoke là0; đây là model mới
học11bước nên không dùng làm kết quả chất lượng hay so với82.78% của ChangeFormer.

Artifacts:

- `results/smoke_unet_levir_20261203/`: config, manifest, environment, checkpoints,
  history và verification.json (số bước10,11; kiểm tra hình dạng/finite/nhãn).
- `results/smoke_unet_levir_inference_20261203/`: metrics, mask và hình lỗi val_1.
- `results/unet_levir_smoke_console_20261203.log`, resume/inference console cùng
  hậu tố ngày: log các lần chạy thật, đều exit0.

Không sửa implementation U-Net/trainer/dataset, không thay thư viện, không sửa
config hay kết quả S2Looking/ChangeFormer. Thư mục full run unet_levir_seed2026
chưa được tạo; lệnh train dài phía trên sẽ bắt đầu một thí nghiệm mới.
