# ChangeFormerV6 — S2Looking_small, nhãn binary từ label/ — 2026-12-07

## Dữ liệu và thiết kế

Người dùng yêu cầu train trước bài toán phát hiện thay đổi nhị phân từ folder
label. Dataset thực tế: `data/S2Looking_small`,800train/100val/200test. Đã đối
chiếu tên Image1/Image2/label và header toàn1100cặp:1024x1024, IDs disjoint giữa
split. Quét pixel toàn1100mask cho thấy modeL, chỉ0/255, không có class index2.

Foreground của label được giải mã thành1, nền0. Không phân biệt xây mới/phá dỡ;
model vẫn nhận đủ hai ảnh trước/sau. N_class=2, logits[B,2,H,W], nhãn long[B,H,W].
Folder mapping chỉ dùng Image1,Image2,label. label1/label2 không tham gia Dataset
huấn luyện; có thể dùng để đối chiếu nhãn trong kiểm tra dữ liệu. Giữ nguyên file
gốc, split và dataset S2Looking đầy đủ/LEVIR đã có. Không tạo bản sao patch trên SSD.

Tỷ lệ pixel foreground đọc từ toàn bộ label:

| Split | Cặp | Pixel thay đổi | Tổng pixel | Tỷ lệ |
|---|---:|---:|---:|---:|
| train |800|10643106|838860800|1.2688%|
| val |100|1283479|104857600|1.2240%|
| test |200|2623190|209715200|1.2508%|

Đây là thống kê nhãn, không phải chỉ số dự đoán trên test.

## Khởi tạo và cấu hình

Config: `configs/changeformer_s2looking_small_label_train.json`.
Chọn khởi tạo bằng checkpoint LEVIR do chính dự án huấn luyện:
`results/changeformer_levir_seed2026_labels_fixed/best.pt`.
Chỉ nạp trọng số mô hình, strict; optimizer/scheduler/scaler được tạo mới.
Đây là transfer sang dataset khác, không resume LEVIR/S2Looking cũ.

Source của smoke được nạp373/373entries, không thiếu/thừa/sai shape, SHA256:
`19d8353c7b8009120e192d67942c8b8126acd252f0b4e204039b9a638b4f7847`.
Source path, hash, từng tham số nạp và điều kiện khởi tạo được lưu trong
pretrained_load.json/initialization.json của run. Không nạp run S2Looking cũ.

AdamW lr1e-4, weight_decay0.01, cosine100epoch, batch1/accumulation1, workers0,
AMP, patch256, CE không trọng số, seed2026. Mean/std0.5 như source checkpoint.
Train random crop/lật/xoay đồng bộ, giữ cả crop không thay đổi; không thêm
positive sampling. Val/test full grid không overlap:1600patch val mỗi epoch,
3200patch test khi người dùng chủ động đánh giá. Best theo F1 class1 toàn val.

## PowerShell

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
python src/urbanchange/train.py --config configs/changeformer_s2looking_small_label_train.json
```

Run riêng: `results/changeformer_s2looking_small_label_seed2026`.
Đây là lệnh train dài100epoch để người dùng chủ động khởi chạy. Resume khi đã có
last.pt của đúng run:

```powershell
python src/urbanchange/train.py --config results/changeformer_s2looking_small_label_seed2026/config.json --resume results/changeformer_s2looking_small_label_seed2026/last.pt
```

Audit và kiểm tra batch (output audit phải là thư mục mới):

```powershell
python -m src.urbanchange audit --config configs/changeformer_s2looking_small_label_train.json --mode quick --samples-per-split 3 --output results/s2looking_small_label_audit_new
python -m src.urbanchange batch --config configs/changeformer_s2looking_small_label_train.json --split train
```

Vẽ loss/evaluate khi có checkpoint train dài:

```powershell
python scripts/plot_history.py --history results/changeformer_s2looking_small_label_seed2026/history.jsonl
python -m src.urbanchange evaluate --config configs/changeformer_s2looking_small_label_train.json --checkpoint results/changeformer_s2looking_small_label_seed2026/best.pt --split val --output results/s2looking_small_label_evaluation_val
```

Test được tách khỏi chọn cấu hình. F1 trên dataset small phải ghi rõ phạm vi;
không coi100ảnh val này là toàn500ảnh val của S2Looking gốc hoặc64ảnh val LEVIR.

## Code và kiểm chứng

Không đổi Dataset/model/loss/metrics: chế độ single-mask đã hỗ trợ nhãn0/255.
Audit được thêm expected_counts tùy cấu hình, vì dữ liệu một mask không đồng
nghĩa với LEVIR. `data.expected_counts` là tham chiếu audit, không sửa split hoặc
thay thông số training; bị loại khỏi chữ ký resume. Config cũ mặc địnhNone,
giữ tham chiếu cũ cho các audit LEVIR/S2Looking. Có kiểm thử override/validation.

Đã audit đúng1100header và9pixel-pair minh họa:
`results/s2looking_small_label_audit_20261207/`. Quét mask đầy đủ là thao tác
kiểm tra dữ liệu bổ sung; scope của audit quick trong JSON vẫn ghi rõ9cặp.

Smoke dùng config riêng `configs/changeformer_s2looking_small_label_smoke.json`,
chỉ12train/1val, giới hạn10updates rồi kiểm tra resume thêm1update. Đây là kiểm
chứng forward/loss/backward/optimizer/checkpoint, không phải kết quả100epoch.
Không tự khởi chạy full training, full val/test inference hoặc search siêu tham số.

Artifacts smoke: `results/smoke_s2looking_small_label_20261207/` và evaluator
`results/smoke_s2looking_small_label_inference_20261207/`. Smoke10updates CE train
0.0419473, val F1=0.0011735 trên đúng ảnh1001; sau resume11updates, evaluator
cho F1=0.0209042 trên cùng1ảnh. Các số này chỉ phục vụ kiểm chứng kỹ thuật,
không phải kết quả full100ảnh val, không chứng minh đã cải thiện chất lượng.

Đã kiểm tra lại373entries trọng số và optimizer hữu hạn, global_step11,
mask1024x1024 chỉ0/255 và đúng1,048,576pixel suy luận. Chín mẫu ở audit khớp
label1 OR label2 tại mọi pixel; đây là kiểm tra thêm, trainer chỉ dùng label/.
Chi tiết: `verification.json` trong smoke run. Console trong results với prefix
s2looking_small_label_ và ngày20261207; cảnh báo interpolation upstream có thể
hiện NativeCommandError từ PowerShell nhưng smoke/resume/evaluate đều exit0.

Review độc lập không có lỗi quan trọng. Log kiểm thử cuối:
`results/s2looking_small_label_checks_20261207.log`: **100tests đạt**, gồmCUDA.
Các run LEVIR/S2Looking đầy
đủ trước đây được giữ nguyên. Thư mục full run mới chưa được tạo trong smoke.
