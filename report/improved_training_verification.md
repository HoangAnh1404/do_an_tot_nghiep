# Kiểm chứng hướng train mới — 17/11/2026

Đã triển khai pretrained LEVIR + mixed-positive crop + weighted CE/Dice theo
yêu cầu người dùng. Kiến trúc V6, nhãn OR, số lớp, split và evaluator giữ nguyên.
Không sửa dữ liệu gốc, checkpoint cũ hoặc mã upstream ChangeFormer.

## Các thay đổi

- Thêm `src/urbanchange/losses.py`: BinaryChangeLoss và ValidationLossMeter.
- Mở rộng `data.py` bằng nhánh crop có thay đổi, retry hữu hạn và metadata.
- Thêm loss/sampling config trong `config.py`, normalize trường bị thiếu
  của checkpoint cũ trước khi so sánh resume.
- Tích hợp objective, global validation loss, crop statistics vào `train.py`.
  Entrypoint trực tiếp mặc định chọn `configs/changeformer_improved.json`.
- Thêm6 cấu hình: baseline, pretrained, +sampling, +weightedCE, +Dice,
  smoke_improved. Mỗi cấu hình có thư mục kết quả riêng.
- Plot đọc objective từ config để ghi đúng nhãn loss. Giữ nguyên mặc định
  plot U-Net mà người dùng đã chọn; thí nghiệm CF mới truyền --history riêng.
- Thêm3 file test, mở rộng test resume và test direct entrypoint; cập nhật README.

## Kiểm thử CPU

Các test mới đã quan sát thất bại trước khi thêm API/logic tương ứng.
Lần cuối: **68/68 test qua trong6.213giây**, với CUDA ẩn khỏi tiến trình test.
Log đầy đủ: `results/improved_training_final_tests.log`.
`compileall -q src scripts tests` hoàn tất không lỗi. Cả12 JSON config đều
được load/validate bằng parser thực.

Các kiểm chứng mới gồm CE bằng PyTorch, CE/Dice theo tay, target weights
normalization, padding chứa nhãn không hợp lệ nhưng bị loại, foreground rỗng,
gradient hữu hạn, validation loss chia thành chunk không đều vẫn khớp toàn bộ,
crop dương rất thưa, ảnh không đổi, retry không đạt ngưỡng, RNG baseline p=0,
val grid/RNG, accumulation cuối thiếu batch, stochastic resume với loss/crop
mới, và resume cấu hình cũ thiếu các trường vừa thêm.

## Smoke thật trên GPU

Lệnh đã chạy hữu hạn:

```powershell
python -m src.urbanchange train --config configs/smoke_improved.json
python -m src.urbanchange train --config configs/smoke_improved.json --resume results/smoke_improved_cuda_20261117/last.pt --max-updates 11
```

Interpreter Python3.8.20, Torch1.10.1/CUDA11.3 trên RTX3050Ti4GB, batch1,
patch256,AMP,10 cặp train và một ảnh val1001 thật. Không dùng dữ liệu tổng
hợp để thay thế mô hình trong smoke này.

Pretrained được nạp strict373/373,0missing/0unexpected/0mismatched. SHA256:

`db0dd783c3c3f27d02f55f24fa8199d2b2b47c422c7f7bd2e4d96e2fa65d69f2`

Nguồn tải binary gốc vẫn chưa xác minh; không đổi metadata này thành khẳng
định đã xác thực release chính thức.

| Mốc | Kết quả |
| --- | --- |
|10batch đầu |7optimizer updates;3AMP overflows được bỏ qua đúng, scale về8192 |
| Kết thúc smoke chính |10updates thành công sau13batch; elapsed train/val25.172s |
| Sau resume |11updates,epoch_next1,next_batch4; thêm1update và val trong11.25s |
| Optimizer state |322 parameter states; các head phụ không tham gia loss cuối |
| Trọng số encoder |Tensor conv đầu khác pretrained tối đa0.0007938575 |
| Model weights |Mọi floating-point tensor trong checkpoint đều hữu hạn |
| Peak Torch CUDA allocated |1,075,244,032byte; không phải tổng bộ nhớ GPU của tiến trình |

Trong10batch đầu có8patch chứa thay đổi;6lượt chọn nhánh positive và4lượt
uniform. Đây là thống kê mẫu smoke, không đại diện toàn tập hay bảo đảm
50% patch dương. Các lượt sau cũng được ghi trong history.

Artifacts trong `results/smoke_improved_cuda_20261117/`: config, environment,
manifest, initialization, pretrained_load, history, summary, best.pt,last.pt,
resume record và `verification.json` chứa các assert/metadata kiểm chứng.

F1 trên một ảnh val của smoke là **0**. Best giữ checkpoint7updates vì các
lần validation sau vẫn bằng0; last chứa11updates. Điều này xác nhận cơ chế
chọn best/tie và kỹ thuật hoạt động, **không chứng minh cải thiện chất lượng**.
Không được dùng smoke này để so sánh với baseline100epoch F1=0.421887.

## Suy luận và plot

Đã nạp `last.pt`11updates bằng loader strict và chạy evaluator độc lập trên
val1001,16patch ghép về1024x1024. Kiểm tra PNG chỉ có0/255 và metrics cộng đủ
1,048,576pixel. TP0,FP0,FN11923,TN1036653; scope selected_subset một ảnh.
Đầu ra: `results/smoke_improved_val_preview_20261117/`.

Đã chạy plot thực từ history smoke, xuất PNG/SVG/CSV/JSON vào
`figures/smoke_improved_20261117/`. Trục được ghi
`CE + foreground soft Dice objective`. Chỉ một record hoàn tất epoch được
vẽ; hai validation của epoch đang dở bị bỏ qua, đúng quy ước script hiện có.

## Review và giới hạn

Review độc lập không phát hiện lỗi nghiêm trọng; xem improved_training_review.md.
Các cảnh báo vendor interpolation, masked-CUDA/deprecation trong test và
cảnh báo scheduler ở bài test overflow giả lập vẫn được ghi nhận. PowerShell
có thể bọc stderr warning của Python thành NativeCommandError trong log dù
process exit0; không coi dòng đó là thất bại của các lệnh smoke đã hoàn tất.

Không cài hay thay phiên bản dependency, không khởi chạy long training,
không chạy full val/test, không tự xóa/ghi đè thí nghiệm cũ. Thư mục
`results/changeformer_improved_seed2026/` chưa được tạo bởi agent; đó là nơi
lệnh train dài của người dùng sẽ bắt đầu. Hiệu quả F1 còn cần thí nghiệm
thực tế theo các cấu hình ablation đã chuẩn bị.

## Bổ sung chẩn đoán NaN/Inf ngày 2026-11-20

Người dùng gặp `ValueError: Out of range float values are not JSON compliant`
khi ghi history sau validation. Điều này chứng tỏ record chứa NaN hoặc Inf;
traceback chưa xác định được trường cụ thể. Không bỏ `allow_nan=False`, không
thay NaN bằng 0 và không thay đổi hyperparameter để che lỗi số học.

Đã kiểm tra `results/changeformer_improved_seed2026/last.pt`: epoch=13,
global_step=45480, next_batch=0. Trọng số, buffer và tensor optimizer đều hữu hạn.
History có 13 record hợp lệ. Checkpoint này lưu trước lần lỗi; công việc sau
checkpoint chưa được lưu không thể khôi phục từ traceback.

`ValidationLossMeter.update` hiện kiểm tra từng tổng CE/Dice trước khi cộng dồn,
báo ngay thành phần không hữu hạn. `validate` bổ sung số batch, pair_id, crop
(y,x,h,w) và trạng thái AMP vào lỗi, trước khi argmax/tính metrics hoặc ghi JSON.
Đây là cải thiện chẩn đoán, chưa chứng minh nguyên nhân số học đã được khắc phục.

Kiểm thử hồi quy mới được chạy trước sửa và thất bại đúng ở việc chưa báo lỗi
NaN/Inf. Sau sửa, toàn bộ **71 tests** đạt trên CPU; log tại
`results/validation_nonfinite_checks_20261120.log`. Padding chứa NaN vẫn bị loại
khỏi loss và không làm thất bại validation.

Kiểm chứng GPU sau sửa: dùng ChangeFormerV6 thật và checkpoint epoch13 trên
val1001 và val1016, tổng32patch/2,097,152pixel, AMP=true. Validation và JSON strict
thành công, loss=0.785920074063072. Báo cáo phạm vi tại
`results/validation_nonfinite_diagnostic_20261120.json`. Chưa tái hiện lỗi gốc
trên tập con này; không chạy lại epoch dài hoặc toàn bộ val/test.

Tiếp tục từ checkpoint đã lưu bằng terminal tại workspace, trong env changeformer:

```powershell
python src\urbanchange\train.py --config results\changeformer_improved_seed2026\config.json --resume results\changeformer_improved_seed2026\last.pt
```

Nếu lỗi số học lặp lại, thông báo mới sẽ xác định batch/crop và thành phần loss
để điều tra tiếp; lệnh resume không bảo đảm lỗi sẽ tự hết.

## Bổ sung cơ chế thử lại FP32 sau lỗi batch349 ngày 2026-11-20

Thông báo người dùng cung cấp xác định batch349/8000, pair1188, crop
(y=768,x=0,h=256,w=256), AMP=true. Cả tổng CE và các tổng dùng cho Dice đều NaN.
Kiểm tra trực tiếp: hai ảnh chuẩn hóa hữu hạn, mask chỉ0/1. Checkpoint mới nhất
đã là epoch14/global_step48976, mọi trọng số/buffer hữu hạn. Với checkpoint14,
patch này chạy được cả AMP và FP32. Bộ trọng số tại lần lỗi tiếp theo chưa được
lưu, nên **chưa thể khẳng định nguyên nhân của lần lỗi gốc chỉ là AMP**.

Đã sửa validation: khi logits ở pixel hợp lệ hoặc thống kê loss không hữu hạn,
nếu lần đầu dùng AMP thì thử lại cùng batch bằng FP32, không cập nhật trọng số.
Meter chỉ cộng tổng sau kiểm tra; metrics chỉ tính sau lần suy luận hợp lệ,
nên không bỏ mẫu hoặc đếm hai lần. Việc thử lại được ghi vào history bằng
`val.fp32_retry_batches`, `val.fp32_retry_samples`, `val.inference_precision`.
AMP trong huấn luyện, optimizer, scheduler, loss, nhãn và config không thay đổi.

Nếu FP32 vẫn lỗi, trainer dừng và lưu atomically `validation_failure.pt` với
trọng số đúng thời điểm lỗi, config, training_epoch, global_step và thông báo
batch/crop. File có `diagnostic_only=true`, không chứa optimizer/scheduler/RNG,
**không dùng để resume**. Giữ nguyên last.pt/best.pt đã validation thành công.
Nhờ đó có thể điều tra trọng số lỗi mà không cần chạy lại cả epoch để lấy mẫu.

Kiểm thử trước sửa tái hiện lỗi NaN CE/Dice trên CUDA bằng convolution có đầu ra
FP32 hữu hạn nhưng vượt miền biểu diễn FP16. Sau sửa, thử lại FP32 khớp kết quả
FP32 trực tiếp, đủ pixel và không đếm trùng. Cũng kiểm thử FP32 vẫn lỗi phải dừng,
giữ checkpoint tốt và lưu đúng trọng số chẩn đoán; padding NaN bị loại; một logit
-Inf nhưng CE hữu hạn vẫn bị phát hiện. Toàn bộ **75 tests đạt**, có chạy hai test
CUDA thật (không skip); log `results/validation_amp_retry_checks_20261120.log`.

Kiểm chứng với ChangeFormerV6 thật trên đúng patch1188: validation AMP và FP32
đều thành công với trọng số checkpoint14. Sau đó thực hiện stress số học có
kiểm soát: chỉ trong RAM, nhân BN scale `model.TDec_x2.diff_c4.2.weight` với10000
để gây overflow FP16. Cơ chế thử lại FP32 thành công một lần, tính đủ65536pixel
và loss khớp chạy FP32 trực tiếp. Đã khôi phục BN scale trong RAM; không lưu
trọng số đã can thiệp, không thay last.pt/best.pt. Stress này là kiểm thử kỹ thuật,
**không phải thí nghiệm chất lượng mô hình hay số liệu S2Looking để báo cáo F1**.
Phạm vi và assert: `results/validation_amp_retry_real_v6_20261120.json`.

Không chạy lại epoch dài hoặc full val/test. Lệnh resume phía trên vẫn dùng
được và nay bắt đầu từ checkpoint14. Nếu FP32 cũng lỗi ở lần chạy sau, cần đọc
`validation_failure.pt` để xác định nguyên nhân; không thay NaN bằng0 hay bỏ mẫu.
