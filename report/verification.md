# Kiểm chứng triển khai — 25/10/2026

Mọi số liệu bên dưới đến từ các lần chạy thực tế trong workspace
`D:\Code\do_an_tot_nghiep`. Không chạy huấn luyện dài hay đánh giá toàn bộ
S2Looking. Không có bảng benchmark hoặc biểu đồ chất lượng được giả định.

## Mã nguồn và môi trường

Tạo package `src/urbanchange/` gồm bộ đọc dữ liệu, audit, adapter V6, U-Net,
loader trọng số, cấu hình/môi trường, trainer/resume, metrics, tiled inference,
trực quan hóa, demo HTTP và CLI. Tạo `configs/`, `tests/`, `scripts/`, README,
requirements phụ trợ và các báo cáo. Không sửa tệp đã có của người dùng.

Không tìm thấy AGENTS.md ở các thư mục tổ tiên hoặc trong workspace.
Workspace gốc không có Git; repository con ChangeFormer có commit
`afd1b7ed640aa265a2c730de958416ae7356a2f9`. Trước và sau triển khai, trạng thái
upstream giống nhau: `M utils.py`, các tệp chưa track trong `checkpoints/`,
`demo_S2Looking.py`, `samples_S2Looking/`. Không hoàn tác các thay đổi đó.
Adapter không cần patch upstream.

Interpreter thật là `D:\Code\envs\changeformer\python.exe`, Python 3.8.20.
PyTorch 1.10.1 / CUDA runtime11.3 / cuDNN8200, RTX3050Ti4GB được nhận.
Không cài/xóa/nâng cấp gói. Phiên bản đầy đủ, GPU và commit được lưu ở
`results/environment.json`, cùng bản snapshot trong mỗi thí nghiệm.

## Dữ liệu thật

`results/data_audit/audit.json` và `manifest.csv` ghi:

| Nội dung | Phạm vi đã kiểm tra |
| --- | --- |
| Train/val/test | 3500 / 500 / 1000 cặp, khớp split đã cho |
| Pairing bốn thành phần | Toàn bộ5000 cặp; không thiếu/trùng stem, không giao ID giữa split |
| Header ảnh/mask | 20000 tệp; RGB, kích thước nhỏ nhất1024×1024 |
| Đọc giá trị điểm ảnh | 9 cặp; ba mỗi split, chọn cố định |
| label1/label2 | Màu xanh dương / đỏ trên nền đen; 0/255, có mask rỗng |
| Phép OR | Khớp mask `label` hợp sẵn trên cả9 cặp đã đọc |
| Minh họa | 9 hình trong `results/data_audit/` |

Đây là audit nhanh, khoảng180.68giây. Các tỷ lệ foreground trong JSON và
`data_recon.md` là của mẫu đã kiểm tra, không phải thống kê toàn bộ pixel.
`--mode full` đã được triển khai nhưng chưa chạy trên dữ liệu thật.

## Kiểm thử tự động

Lệnh từ workspace:

```powershell
$py = 'D:\Code\envs\changeformer\python.exe'
& $py -m unittest discover -s tests -v
```

Bộ kiểm thử 45 trường hợp đã qua; lần cuối chạy trong 4.369 giây.
Log đầy đủ: `results/unit_tests_final.log`. `compileall` trên src/scripts/tests
cũng hoàn tất không lỗi; CLI batch của cả train và val đã được chạy trực tiếp.
Bao phủ OR màu có chồng lấn, palette/alpha, giá trị không hợp lệ, crop/lật/xoay
đồng bộ, split/metadata/duplicate, tensor0/1, grid cố định, tái ghép ảnh lệch
kích thước, padding, confusion counts theo tay, logits sai shape/NaN,
thực thể V6 thật, U-Net forward/backward, wrapper/prefix/checkpoint shape,
partial loading, CE/accumulation, resume, HTTP/upload/demo.

Ví dụ TP=FP=FN=TN=1 đã được assert P=R=F1=0.5, IoU=1/3. Resume được so sánh
end-to-end với run liên tục bằng ảnh tạm tổng hợp, tiny model có dropout,
crop ngẫu nhiên và AdamW: trọng số, optimizer và scheduler khớp từng tensor.
AMP overflow được mô phỏng trên CPU để kiểm tra đếm cập nhật/scheduler;
không gọi đó là kiểm chứng huấn luyện AMP thành công trên GPU.

Review độc lập phát hiện2 lỗi biên; kiểm thử hồi quy đã quan sát thất bại
trước sửa và qua sau sửa. Chi tiết ở `code_review.md`.

## ChangeFormerV6 trên ảnh S2Looking thật

Khởi tạo random, seed2026, embed_dim256,41,026,674tham số. Batch1, patch256,
workers0, CE đầu ra cuối, AdamW lr1e-4/weight_decay0.01, CPU/FP32.
Train dùng10 ID đầu theo thứ tự stem của split train, không lọc crop rỗng;
val chỉ dùng ID1001 nhưng quét đủ16 patch phủ toàn ảnh1024×1024.

| Kiểm chứng | Kết quả thực tế |
| --- | --- |
| Smoke ban đầu | 10 optimizer updates,148.375giây cho train+val (không gồm mọi bước khởi tạo/I/O sau đó) |
| Loss train trung bình | 0.6157365441 |
| Lưu checkpoint | `results/smoke_changeformer_cpu/{best,last}.pt` |
| Resume thực | Nạp last, cập nhật thêm1 bước; global_step11,epoch1,next_batch1;58.328giây train+val |
| Trọng số thay đổi so với random ban đầu | 322 parameter tensors; max absolute difference0.0010159704834 tại checkpoint10 |
| Optimizer state | 322 parameter states tại checkpoint11; các head phụ không dùng cho loss cuối |
| Strict nạp checkpoint dự án | 373 entries,0thiếu/0dư/0sai shape |

`best.pt` giữ checkpoint10 vì validation F1 sau resume vẫn bằng0;
`last.pt` chứa bước11. Config, nguồn khởi tạo, dataset fingerprint, RNG,
optimizer, scheduler và scaler đều được lưu. `history.jsonl` giữ cả hai
lần validation, thay vì chỉ giữ summary cuối.

Sau10 bước, đánh giá ảnh gốc val1001 cộng đủ1,048,576pixel:
TP0,FP0,FN11,923,TN1,036,653; precision/recall/F1/IoU đều0.
Đây là smoke từ random, **không phải kết quả mô hình đã huấn luyện đầy đủ**.

Các đầu ra đã tạo thực:

- `results/smoke_evaluation/metrics.json` và CSV: evaluator độc lập đọc lại
  checkpoint10, dự đoán16patch rồi ghép; kết quả trùng validation của trainer.
- `results/smoke_evaluation/predictions/1001.png`: mask1024×1024,0/255.
- `results/smoke_evaluation/figures/1001.png`: before/after/GT/pred/overlay,
  TP/FP/FN/TN có chú giải; đã mở và kiểm tra trực quan.
- `results/smoke_prediction/`: suy luận không nhãn cho train1 ở1024×1024,
  mask/figure/config/ratio JSON; tỷ lệ dự đoán thay đổi0 trong lần smoke này.
- `results/delivery_verification.json`: assert trọng số đã đổi, checkpoint
  resume và kích thước/giá trị PNG.

## U-Net đối chứng

`configs/unet_smoke.json` đã chạy2 cập nhật trên2 cặp train thật, CPU256,
base_channels32, cùng mean/std, crop, CE, optimizer và một ảnh val1001.
Thời gian train+val10.313giây. Checkpoint ở `results/smoke_unet_cpu/`.
Evaluator độc lập nạp lại checkpoint và xuất
`results/smoke_unet_evaluation/`, đủ1,048,576pixel.

Counts từ lần kiểm tra này là TP157,FP14804,FN11766,TN1021849.
Các số này chỉ xác nhận luồng U-Net/evaluator hoạt động. Hai mô hình chạy
smoke khác số bước; không được dùng số đo này để kết luận mô hình nào tốt hơn.
Các cấu hình100epoch cho hai mô hình hiện mới được chuẩn bị.

## Demo thực

`scripts/verify_delivery.py` khởi tạo HTTPServer ở127.0.0.1 với cổng tạm,
GET `/health` và `/` trả200. POST `/api/predict` dùng checkpoint10 và crop
256×256 của cặp train1 thật, trả200. PNG tải xuống đúng256×256, chỉ0/255;
tỷ lệ pixel khớp mask,0 trong lần này. Đã lưu `results/demo_mask.png`,
`results/demo_overlay.png` và metadata trong `delivery_verification.json`.
Server kiểm chứng đã được đóng sau test; không để tiến trình nền chạy lâu.
Kiểm tra HTTP thực này không phải kiểm tra tương tác trực tiếp trong trình
duyệt. Các unit test kiểm tra cache, lỗi ảnh, giới hạn và HTTP status.

Demo và CLI dùng cùng `predict_pair`, cùng loader checkpoint/mean/std;
không có mô hình thay thế trong kiểm chứng HTTP thực.

## Bước còn bị chặn và giới hạn

CUDA đã nhận GPU nhưng các thử nghiệm huấn luyện thực thất bại ở convolution
cuDNN. Diagnostics hữu hạn được lưu tại:

- `results/cuda_deterministic.json`: AMP, deterministic=true, lỗi backward.
- `results/cuda_nondeterministic.json`: đổi riêng deterministic=false, vẫn lỗi.
- `results/cuda_fp32.json`: tắt riêng AMP, vẫn lỗi; có số đo RAM/commit.

Ở lần FP32, trước forward còn khoảng1.37GB commit; lúc lỗi còn4,255,744byte,
RAM khả dụng670.5MB. CUDA allocator peak936,274,944byte, GPU báo còn khoảng
742.7MB lúc lỗi. Các giá trị cho thấy **Windows cạn bộ nhớ commit** trong
lần chạy; không đủ căn cứ gọi đây chỉ là CUDA tensor OOM. Trước đó một lần
import Torch đồng thời cũng gặp WinError1455 (paging file too small).
Một convolution CUDA nhỏ FP32/AMP đã chạy được, nhưng V6 GPU backward chưa
được kiểm chứng thành công. Không tự thay pagefile, đóng ứng dụng người dùng,
đổi driver hay bộ PyTorch/CUDA. Cần giải phóng bộ nhớ hệ thống rồi thử lại
`configs/smoke_cuda.json`; không tự chuyển huấn luyện dài sang CPU.

Các tác vụ chưa chạy: full pixel audit, huấn luyện100epoch, full val/test,
thí nghiệm transfer trên S2Looking và so sánh công bằng hai mô hình.
Pretrained LEVIR có sẵn đã được kiểm tra compatibility trên CPU, nguồn tải
binary chưa được xác minh độc lập; không coi stored metric là kết quả mới.

PowerShell hiện chặn script `.ps1` bằng Execution Policy. Các entrypoint
Python chạy trực tiếp trong PowerShell đã được kiểm chứng; không cần đổi
chính sách hệ thống. Upstream còn cảnh báo interpolation `align_corners`;
không sửa vendor chỉ để tắt warning. Regression AMP/overflow giả lập có thể
phát cảnh báo scheduler do optimizer được tái tạo, trong khi test xác nhận
trạng thái LR cuối khớp chính xác run liên tục.

Xem README để có đầy đủ lệnh audit/batch/smoke/train/resume/evaluate/predict/demo.
Không thiếu dữ liệu thật hoặc checkpoint để tiếp tục; bước cần giải quyết
trước huấn luyện GPU dài là bộ nhớ hệ thống và smoke CUDA thành công.
