# Huấn luyện ChangeFormerV6 trên LEVIR-CD

## Dataset thực tế và nhãn

Thư mục được người dùng xác nhận ngày2026-12-01: `D:\Code\do_an_tot_nghiep\data\LEVIR_CD`.
Không dùng thư mục ZIP cũ `data/LEVIR-CD`. Cấu trúc:

```text
data/LEVIR_CD/
  train/ A/ B/ label/    445 cặp
  val/   A/ B/ label/     64 cặp
  test/  A/ B/ label/    128 cặp
```

637cặp có đủ ảnh và nhãn cùng stem, split không trùng ID. Đã kiểm tra tất cả
header:1024x1024, ảnhRGB, maskL. Audit quick ban đầu giải mã9cặp (3/split), chỉ
thấy0/255. Quét toàn bộ637mask sau đó phát hiện thêm156/254. Bộ đọc single-mask
hiện dùng ngưỡng128 cho grayscale8bit, giữ nguyên mask vốn0/1; tensor chỉ0/1.
Tỷ lệ pixel thay đổi trong audit quick chỉ
đại diện các mẫu đã giải mã, không phải tỷ lệ toàn dataset. Không sửa dữ liệu,
chia lại split hoặc tạo patch trên SSD. Bỏ qua metadata và các thư mục checkpoint
BIT_LEVIR/PAM-pretrain nằm ngoài train/val/test.

LEVIR có một nhãn thay đổi công trình nhị phân. Khác với S2Looking, không hợp
hai mặt nạ độc lập. Folder mapping mới `{"a":"A","b":"B","label":"label"}`
chỉ định chế độ này. Trong PairRecord, field new giữ đường dẫn label để tương
thích API cũ, dem=None; không giả lập nhãn phá dỡ. Dataset trả metadata string
rỗng cho path_dem để DataLoader vẫn collate được. Manifest lưu ba file thật.
S2Looking vẫn dùng label1 OR label2 như trước.

## Lựa chọn thí nghiệm

Config `configs/changeformer_levir_train.json`: ChangeFormerV6 chính thức,
hai ảnhRGB đầu vào và2logits cuối. Khởi tạo ngẫu nhiên seed2026; pretrained=null,
không nạp checkpoint tác vụ LEVIR đã huấn luyện trước, BIT hoặc PAM. Điều kiện
này tạo baseline có nguồn khởi tạo rõ ràng. Không hứa một mức F1 cụ thể.

Loss CE không trọng số và crop train đồng đều, để không mang tổ hợp crop dương/
CE[1,4]/Dice của thí nghiệm S2 sang dataset mới mà chưa đánh giá. AdamW lr1e-4,
weight_decay0.01, cosine100epoch; batch1, accumulation1, AMP, workers0, patch256.
Mean/std mỗi kênh0.5. Lật/xoay đồng bộ A/B/label. Val/test dùng lưới cố định không
chồng lấn;445batch train và64x16=1024patch val mỗi epoch. Chỉ val chọn best F1 lớp1.

## Các lệnh PowerShell

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
```

Audit nhanh và kiểm tra batch (đổi output nếu thư mục đã có kết quả):

```powershell
python -m src.urbanchange audit --config configs/changeformer_levir_train.json --mode quick --samples-per-split 3 --output results/levir_audit_new
python -m src.urbanchange batch --config configs/changeformer_levir_train.json --split train
```

Huấn luyện đầy đủ do người dùng chủ động khởi chạy:

```powershell
python src/urbanchange/train.py --config configs/changeformer_levir_train.json
```

Kết quả ở `results/changeformer_levir_seed2026`: config, environment/commit,
manifest, history.jsonl, best.pt, last.pt. Trainer báo tiến độ train/validation/
checkpoint. Mặc định train.py không có --config vẫn dùng S2; phải chỉ rõ LEVIR.
Resume giữ nguyên dữ liệu, loss, model, optimizer/schedule và seed:

```powershell
python src/urbanchange/train.py --config results/changeformer_levir_seed2026/config.json --resume results/changeformer_levir_seed2026/last.pt
```

Thí nghiệm mới khác, không ghi đè run cũ:

```powershell
python src/urbanchange/train.py --config configs/changeformer_levir_train.json --run-dir results/changeformer_levir_seed2026_run2
```

Vẽ loss và đánh giá val khi đã có checkpoint train dài:

```powershell
python scripts/plot_history.py --history results/changeformer_levir_seed2026/history.jsonl
python -m src.urbanchange evaluate --config configs/changeformer_levir_train.json --checkpoint results/changeformer_levir_seed2026/best.pt --split val --output results/levir_evaluation_val
```

Chỉ đánh giá test sau khi chốt cấu hình/checkpoint, không dùng test thử lựa chọn:

```powershell
python -m src.urbanchange evaluate --config configs/changeformer_levir_train.json --checkpoint results/changeformer_levir_seed2026/best.pt --split test --output results/levir_evaluation_test
```

## Dung lượng và tái lập

Ổ D từng hết chỗ khi giải nén; sau khi người dùng giải phóng, có khoảng16.6GiB
trống trước smoke. Mỗi checkpoint optimizer đầy đủ của V6 khoảng493MB. LEVIR
config yêu cầu tối thiểu2GiB trống trước khi tạo file run, để có chỗ cho last/best
và file lưu tạm; có thể cấu hình train.min_free_disk_gb. Tham số dung lượng là
điều kiện vận hành, không thay chữ ký huấn luyện khi resume. Không tự xóa tệp
người dùng. Các config cũ mặc định min_free_disk_gb=0 để giữ cách vận hành cũ.

Môi trường smoke: Python trong `D:\Code\envs\changeformer`, PyTorch1.10.1,
CUDA11.3, RTX3050Ti Laptop. Commit ChangeFormer:
`44d295a844f399bdd8e80c95fa5921044030dc74`. Không cài/thay dependency.

## Kiểm chứng đã thực hiện

Audit thật: `results/levir_audit_20261201/audit.json` và manifest/9hình minh họa.
Toàn bộ637cặp được kiểm tra header,9cặp được kiểm tra pixel. Không full pixel audit.

Smoke thật bằng V6, config `configs/changeformer_levir_smoke.json`: chọn12cặp
train,1cặp val (`val_1`), giới hạn10optimizer updates. Đã đạt10updates/10batches,
train CE0.6282362, val CE0.4957874, lưu last/best; resume thêm1update thành11,
val CE0.5147994. Cả hai lần F1 trên đúng1ảnh val là0; đây là kiểm chứng kỹ thuật
với trọng số mới học11bước, không phải đánh giá chất lượng hoặc kết quả train dài.
Đã chạy evaluator độc lập từ last.pt11updates trên1cặp val.

Artifacts: `results/smoke_changeformer_levir_20261201/`,
`results/levir_smoke_inference_20261201/`; console log levir_smoke/resume/inference
trong results. Cảnh báo interpolation của upstream có thể được PowerShell bọc
thành NativeCommandError trong log; các lệnh smoke/resume/evaluate đều exit0.
Không sửa implementation kiến trúc của bên thứ ba.

Các bài kiểm thử bao gồm single-mask decode/collation, thiếu nhãn, split leak,
manifest3file, checkpoint/resume, audit và disk preflight. Log cuối:
`results/levir_final_tests_20261201.log`: **95tests đạt**, gồm các bàiCUDA thật.
Trọng số373entries và optimizer được kiểm tra hữu hạn; last.pt có11updates,
manifest3file/cặp, mask PNG1024x1024 chỉ0/255. Metadata/assert tại
`results/smoke_changeformer_levir_20261201/verification.json`.
Review độc lập không có lỗi quan trọng;
đã bổ sung việc không so sánh disk guard trong chữ ký resume theo gợi ý review.

**Chưa chạy**100epoch LEVIR, full val/test đánh giá chất lượng hoặc calibration
ngưỡng LEVIR. Checkpoint smoke không được dùng thay cho kết quả thực nghiệm đó.

## Sửa lỗi mask254 ngày2026-12-01

Run người dùng dừng khi đọc train_18.png vì bộ đọc ban đầu yêu cầu chính xác
0/1/255. Kiểm tra637mask cho thấy24mask train,3val,5test có156/254; các giá trị
thực tế toàn dataset là0,156,254,255. Decoder LEVIR dùng>=128 cho foreground,
bằng0/1 giữ nguyên. Với các giá trị thực tế này, kết quả cũng đúng bằng nonzero.
Không chia nguyên255 (sẽ làm254 thành0), không bỏ mẫu và không sửa nhãn trên đĩa.
Train/val/test/audit đều đi qua cùng decoder; S2Looking vẫn đọc nghiêm ngặt và
hợp hai mặt nạ như trước.

98tests đạt sau sửa, gồm boundary127/128,156/254, bảo toàn mask0/1, bytes file
không đổi và audit nhất quán. Log `results/levir_mask_fix_tests_20261201.log`.
Quét mask đầy đủ và bước GPU trên chính train_18 được lưu tại
`results/levir_mask_decoder_verification_20261201.json`.

Run lỗi `results/changeformer_levir_seed2026` chỉ có metadata, chưa có last.pt,
nên không resume được phần trọng số chưa lưu. Giữ nguyên thư mục này và chạy
lại vào một thư mục mới:

```powershell
python src/urbanchange/train.py --config configs/changeformer_levir_train.json --run-dir results/changeformer_levir_seed2026_labels_fixed
```

Checkpoint của lần chạy này nằm trong thư mục labels_fixed. Khi evaluate/predict
phải chỉ đúng `--checkpoint results/changeformer_levir_seed2026_labels_fixed/best.pt`.
