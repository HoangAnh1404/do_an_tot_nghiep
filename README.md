# Phát hiện thay đổi công trình từ ảnh vệ tinh

Pipeline cho đồ án “Phân đoạn và phát hiện thay đổi sử dụng đất đô thị hóa
bằng ảnh vệ tinh”. Phạm vi hiện tại là **thay đổi công trình nhị phân** trên
hai ảnh đã căn chỉnh, gồm xây mới hoặc phá dỡ. Kết quả không phải bản đồ
phân loại mọi loại sử dụng đất hay mọi hình thức đô thị hóa.

Mã dự án nằm trong `src/urbanchange/`. Kiến trúc chính gọi trực tiếp
`ChangeFormerV6` của repository bên thứ ba; không sửa mã hoặc dữ liệu gốc.

## Trạng thái đã kiểm chứng

- Có dữ liệu thật: train **3500**, val **500**, test **1000** cặp.
- Audit nhanh kiểm tra **5000 cặp / 20000 header**; đọc điểm ảnh **9 cặp**.
  Tất cả header là RGB, kích thước nhỏ nhất 1024×1024. Tỷ lệ lớp thay đổi
  trong audit nhanh chỉ mô tả các ảnh được lấy mẫu.
- ChangeFormerV6 thật, 41.026.674 tham số, đã forward/backward, AdamW
  **10 cập nhật trên CPU**, batch 1, patch 256, ảnh S2Looking thật.
- Đã lưu checkpoint đầy đủ. Các kiểm chứng resume, suy luận và demo được
  ghi riêng trong [báo cáo kiểm chứng](report/verification.md).
- Người dùng đã hoàn tất baseline random100epoch trong
  `results/changeformer_s2looking_4/`: best full-val F1=0.421887 ở epoch99.
- Hướng cải tiến dùng pretrained LEVIR, crop có thay đổi xen kẽ crop ngẫu
  nhiên, weighted CE+Dice. Xem [hướng dẫn thí nghiệm mới](report/improved_training.md).
  Chưa có kết quả full training của hướng này để khẳng định F1 cải thiện.
- Lỗi bộ nhớ CUDA/Windows ở giai đoạn đầu được giữ làm bằng chứng lịch sử
  tại `results/cuda_fp32.json`; các lần train GPU sau đó đã chạy được.
- Không tự khởi chạy huấn luyện dài hoặc full test trong phiên chỉnh sửa.
  **Chưa có benchmark so sánh công bằng hai mô hình.**

## Cấu trúc

```text
do_an_tot_nghiep/
  ChangeFormer/                   # upstream + các tệp sẵn có của người dùng
  data/S2Looking/{train,val,test}/ # ảnh và nhãn gốc, không tạo patch trên đĩa
  src/urbanchange/
    data.py                       # pairing, mask OR, crop/augmentation, grid
    audit.py                      # audit nhanh/đầy đủ và manifest
    models.py                     # adapter ChangeFormerV6, factory
    unet.py                       # U-Net Early Fusion 6 kênh, độc lập
    weights.py                    # kiểm tra checkpoint và báo cáo nạp
    losses.py                     # CE/weighted CE + foreground soft Dice
    config.py, environment.py     # JSON, đường dẫn, seed/phụ thuộc/revision
    train.py                      # CE cuối, AdamW, AMP, resume, chọn best
    metrics.py                    # confusion counts toàn tập, lớp 1
    inference.py                  # ghép ảnh gốc và đánh giá chung
    visualize.py                  # mask, overlay, hình TP/FP/FN/TN
    demo.py                       # HTTP demo cục bộ dùng chung inference
    cli.py, __main__.py            # entrypoint có __main__ guard
  configs/                        # smoke CPU/CUDA, train/eval CF, train U-Net
  scripts/                        # PowerShell runner, chẩn đoán CUDA hữu hạn
  tests/                          # unittest, dữ liệu nhỏ trong thư mục tạm
  notebooks/, figures/            # giữ nguyên cho khảo sát và báo cáo
  report/                         # thiết kế, nguồn checkpoint, bằng chứng
  results/                        # audit, log, checkpoint và đầu ra chạy thật
```

## Môi trường Windows / PowerShell

Chạy các lệnh từ workspace thật, dùng đúng interpreter (Python trên PATH
hiện là Python 3.12, khác môi trường đồ án):

```powershell
Set-Location D:\Code\do_an_tot_nghiep
$py = 'D:\Code\envs\changeformer\python.exe'
& $py -m src.urbanchange environment --output results/environment.json
& $py -m unittest discover -s tests -v
```

Môi trường được kiểm tra: Python 3.8.20; PyTorch 1.10.1, CUDA runtime 11.3,
cuDNN 8.2; torchvision 0.11.2; timm 0.4.12; einops 0.3.2;
NumPy 1.23.5; Pillow 9.5.0; SciPy 1.10.1. Không cần cài pytest, PyYAML hay
Streamlit. Demo sử dụng thư viện HTTP có sẵn của Python để giữ nguyên bộ
phụ thuộc đang hoạt động. Danh sách phiên bản đầy đủ nằm trong
`results/environment.json` và `environment.json` của mỗi thí nghiệm.

`ChangeFormer/requirements.txt` là bản export conda Linux cũ, không dùng
nguyên tệp đó để cài trên Windows. Khi thiếu phụ thuộc phụ trợ, có thể dùng
`requirements-project.txt` trong môi trường đã có PyTorch/CUDA phù hợp;
không cần cài lại môi trường hiện tại. Mọi thay đổi môi trường phải kiểm tra
lại `environment`, unit tests và smoke trước huấn luyện dài.

`scripts/run.ps1` là wrapper tùy chọn. Execution Policy hiện tại của Windows
chặn chạy tệp `.ps1`; các lệnh `& $py -m ...` trong tài liệu đã được kiểm
tra trực tiếp và không cần thay đổi chính sách đó.

Không tự chạy nhiều tiến trình Torch cùng lúc trên máy 16 GB. Trong phiên
kiểm chứng, cả tải CUDA/cuDNN và các tiến trình kiểm thử đồng thời đã gặp
giới hạn bộ nhớ Windows. Xem số đo thực tế trong báo cáo; không kết luận
đó chỉ là thiếu VRAM. Cấu hình CUDA vẫn sẵn có để thử lại sau khi giải phóng
bộ nhớ hệ thống. CPU smoke là cấu hình đã chạy thành công.

## Định dạng dữ liệu và nhãn

```text
data/S2Looking/train/
  Image1/1.png
  Image2/1.png
  label1/1.png
  label2/1.png
  label/1.png     # tệp hợp sẵn có; chỉ audit đối chiếu, không dùng huấn luyện
```

`val/` và `test/` có cùng cách tổ chức. Nếu cần chuẩn bị lại dữ liệu, giải
nén bộ ảnh S2Looking vào đúng thư mục trên, giữ split gốc; các folder role
có thể đổi trong `data.folders` thành `{"a":"Image1", "b":"Image2",
"new":"label1", "dem":"label2"}`. Tên file ghép theo stem không phân biệt
hoa/thường; stem trùng qua extension, thiếu thành phần hay xuất hiện trong
nhiều split đều gây lỗi. Không di chuyển mẫu để ép đủ số lượng. Bộ quét bỏ
qua `__MACOSX`, dotfiles và AppleDouble.

Trên 9 ảnh đã đọc điểm ảnh, foreground của `label1` là xanh dương
`[0,0,255]`, `label2` là đỏ `[255,0,0]`; nền là đen. Bộ đọc giải mã mỗi mask
bằng **bất kỳ kênh RGB khác 0**, bỏ alpha, rồi lấy `M = new OR dem`.
Chấp nhận giá trị kênh 0/1/255, từ chối giá trị khác. Palette được giải mã
thành màu trước khi đọc foreground. Không chia mask 255 hai lần.

Nhãn 0 nghĩa là không có thay đổi công trình theo chú giải; công trình
ổn định thuộc lớp 0. Vùng chồng lấn hai nhãn vẫn bằng 1. Tensor `M` là
`long [B,H,W]`, chỉ có 0/1; `A,B` là `float [B,3,H,W]`;
đầu ra cuối là logits `[B,2,H,W]`.

## Audit và kiểm tra batch

```powershell
& $py -m src.urbanchange audit --config configs/changeformer_train.json --mode quick --samples-per-split 3 --output results/audit_quick_new
& $py -m src.urbanchange batch --config configs/smoke.json --split train
& $py -m src.urbanchange batch --config configs/smoke.json --split val
```

Audit nhanh vẫn đối chiếu toàn bộ tên file và header của bốn thành phần,
chỉ đọc điểm ảnh một số cặp được chọn cố định. `audit.json` ghi rõ phạm vi,
giá trị/màu nhãn, phần chồng lấn và tỷ lệ foreground của từng ảnh; kèm
`manifest.csv` và hình minh họa. Kết quả đã chạy nằm ở `results/data_audit/`.
Audit đầy đủ có thể tốn nhiều thời gian, chỉ chạy chủ động:

```powershell
& $py -m src.urbanchange audit --config configs/changeformer_train.json --mode full --output results/audit_full
```

## Cấu hình và tiền xử lý

Các JSON trong `configs/` ghi đè mặc định tại `src/urbanchange/config.py`.
Đường dẫn tương đối luôn tính từ workspace, không phụ thuộc thư mục gọi
Python. `config.json` trong kết quả lưu cấu hình đã mở rộng đầy đủ.
Boolean phải là `true`/`false` của JSON; chuỗi `"False"` bị từ chối.

Baseline lấy một crop ngẫu nhiên cho mỗi cặp/epoch, không lọc patch rỗng;
lật ngang/dọc, xoay 0/90/180/270 độ đồng bộ hai ảnh, nhãn và valid mask.
Val/test quét lưới 256 không chồng lấn. Padding nằm ngoài ảnh bị loại khỏi
loss/metrics, và bị cắt khi ghép. Không resize ảnh/mask để ép kích thước;
mọi resize mask trong hình minh họa dùng nearest-neighbor.

Ảnh được đổi về RGB, chia 255 rồi chuẩn hóa mean/std `[0.5,0.5,0.5]`,
theo code CD của upstream. Không tự áp dụng ImageNet normalization.
Checkpoint do dự án lưu là nguồn quyết định kiến trúc, patch và mean/std
cho suy luận; checkpoint bên thứ ba dùng giá trị trong cấu hình được chọn.

Cấu hình cải tiến chọn nhánh foreground-anchored với xác suất 0.5; phần
còn lại vẫn là crop ngẫu nhiên đều. Nhánh dương thử tối đa 10 vị trí nhằm
đạt tỷ lệ thay đổi 0.001 trên pixel hợp lệ; nếu không đạt thì giữ crop có
tỷ lệ tốt nhất. Ảnh không có nhãn thay đổi vẫn được giữ và lấy crop nền.
Tỷ lệ 0.5 là xác suất chọn nhánh, không bảo đảm 50% patch toàn epoch là dương.
Val/test vẫn quét toàn ảnh bằng lưới cố định, không dùng nhánh lấy crop này.

## Smoke, huấn luyện và resume

Có thể mở `src/urbanchange/train.py` rồi chọn **Run Python File in Terminal**
trong VS Code, hoặc chạy trực tiếp khi terminal đã dùng môi trường
`changeformer`:

```powershell
python src/urbanchange/train.py
```

Không truyền tham số sẽ dùng **`configs/changeformer_improved.json`**:
CUDA, 100 epoch, khởi tạo từ checkpoint LEVIR và weighted CE+Dice. Lưu vào
`results/changeformer_improved_seed2026/`, tách khỏi các run cũ. File tự
thiết lập package để import tương đối hoạt động, kể cả
khi VS Code gọi bằng đường dẫn tuyệt đối từ thư mục khác. Có thể ghi đè
cấu hình và truyền các tham số train/resume sẵn có:

```powershell
python src/urbanchange/train.py --config configs/smoke.json --run-dir results/direct_smoke_repeat
python src/urbanchange/train.py --resume results/changeformer_improved_seed2026/last.pt
```

Lệnh smoke dưới đây chạy hữu hạn 10 cập nhật, 10 cặp train và 1 cặp val
đã chọn, CPU, ChangeFormerV6 thật, patch 256. Đổi run_dir để chạy lại và
giữ nguyên bằng chứng đã có:

```powershell
& $py -m src.urbanchange train --config configs/smoke.json --run-dir results/smoke_cpu_repeat
```

Thử GPU hữu hạn sau khi xử lý bộ nhớ hệ thống:

```powershell
& $py -m src.urbanchange train --config configs/smoke_cuda.json
```

Huấn luyện dài của hướng mới **chưa được tự chạy**. Cấu hình chung: batch thực 1,
workers 0, patch 256, AdamW, lr `1e-4`, weight decay `0.01`, 100 epoch,
seed 2026, AMP trên CUDA, cosine LR theo epoch. Baseline dùng CE; cấu hình
mới dùng CE trọng số lớp [1,4]+Dice lớp 1, hệ số 1:1 và smoothing 1. Tất cả chỉ
giám sát đầu ra cuối; không softmax trước CE và không auxiliary loss. Scheduler chỉ bước
khi kết thúc epoch có cập nhật thành công; GradScaler overflow không
được đếm thành optimizer update. Có thể tăng `accumulation_steps`, cửa
sổ cuối thiếu batch vẫn được chia loss theo số batch thực.

```powershell
& $py -m src.urbanchange train --config configs/changeformer_improved.json
& $py -m src.urbanchange train --config configs/changeformer_improved.json --resume results/changeformer_improved_seed2026/last.pt
```

Mỗi run có config, môi trường, manifest/fingerprint, nguồn khởi tạo,
`history.jsonl`, `run_summary.json`, `last.pt` và `best.pt`. Best được chọn
bằng **F1 lớp 1 cộng confusion counts trên val**, không dùng test.
Nếu F1 bằng nhau, giữ best trước. Dữ liệu chọn để validation được ghi
bằng ID và scope; giới hạn smoke không được gọi là toàn bộ val.

Để vẽ đường loss từ lịch sử đã lưu, chạy:

```powershell
python scripts/plot_history.py --history results/changeformer_improved_seed2026/history.jsonl
```

Lệnh trên đọc lịch sử thí nghiệm mới, lấy `train.loss` và `val.loss` của các
epoch hoàn tất, rồi xuất PNG300dpi, SVG và CSV vào thư mục figures tương ứng.
Trục loss tự đọc objective trong config, nên CE+Dice không bị gắn nhãn CE thuần.
Giữ nguyên mặc định plot_history.py do người dùng chọn cho U-Net. Không làm mượt
hoặc suy diễn thêm số liệu. Chạy lại lệnh để cập nhật sau các epoch mới;
chỉ các bản ghi đã được lưu sau validation mới xuất hiện trên biểu đồ.
Có thể chọn thí nghiệm khác bằng `--history <đường_dẫn_history.jsonl>`.

Vẽ loss, chỉ số theo epoch và tương quan cho run S2Looking_small hiện tại:

```powershell
python scripts/plot_history.py --history results/changeformer_s2looking_small_label_seed2026/history.jsonl
```

Output ở `figures/changeformer_s2looking_small_label_seed2026/`: loss_curve,
metrics_curve, correlation_scatter và correlation_matrix (PNG300dpi/SVG), CSV
theo epoch, ma trận Pearson và JSON metadata. Chạy lại để cập nhật theo log mới.
Script không dùng Torch/GPU, không sửa log/checkpoint. Tương quan chỉ mô tả
biến động qua các epoch phụ thuộc nhau; không chứng minh nhân quả. F1/IoU có
quan hệ toán học nên không diễn giải tương quan cao như phát hiện độc lập.
Hướng dẫn đọc biểu đồ: [đồ thị kết quả và tương quan](report/training_result_plots.md).

Sau 3.500 lượt train ở batch size 1, chương trình chạy validation trên 500 ảnh gốc,
tức 8.000 patch 256×256. Terminal in giai đoạn/epoch, tiến độ validation ở batch
đầu, mỗi 100 batch và batch cuối, ETA, metrics và trạng thái lưu checkpoint.
Checkpoint và history được ghi sau khi validation hoàn tất. Khi hoàn tất
toàn bộ số epoch sẽ in `Training complete`; run giới hạn bước in
`Update limit reached`. Tiến trình đã khởi động trước khi thêm log này
tiếp tục dùng mã đã nạp, cần để nó chạy tiếp thay vì khởi động lại chỉ để
nhận log mới.

Khi validation dùng AMP phát sinh NaN/Inf ở logits hoặc thống kê loss,
trainer thử lại đúng batch đó một lần bằng FP32. Chỉ kết quả hợp lệ được
cộng vào loss/metrics; padding vẫn bị loại. History ghi `val.fp32_retry_batches`,
`val.fp32_retry_samples` và `val.inference_precision` để kiểm tra số lần thử lại.
Nếu FP32 cũng lỗi, trainer lưu `validation_failure.pt` chứa trọng số, cấu hình
và thông báo lỗi để chẩn đoán, rồi dừng. File này chỉ phục vụ chẩn đoán,
không phải checkpoint resume; tiếp tục từ `last.pt` đã validation thành công.
Xem [kiểm chứng xử lý NaN/Inf](report/improved_training_verification.md).

Checkpoint resume lưu trọng số, optimizer, scheduler, scaler, epoch,
batch tiếp theo, global step, best F1, số cập nhật trong epoch, cấu hình,
nguồn khởi tạo, fingerprint dữ liệu và RNG Python/NumPy/Torch/CUDA.
Lưu ở ranh giới optimizer update, ghi tạm rồi thay thế file. Sampler theo
seed+epoch, khôi phục RNG crop/dropout. Trainer giữ workers=0 để bảo đảm
tiếp tục đúng; cấu hình khác mô hình/dữ liệu/optimizer/schedule bị từ chối.
Không tự nối checkpoint của thí nghiệm khác. Có thể bỏ/tăng giới hạn
`max_updates`, nhưng không đổi số epoch của cosine schedule khi resume.
`--max-updates` tính **tổng** cập nhật kể cả trước resume.

Kiểm chứng resume thực tế của smoke (chạy thêm đúng một cập nhật):

```powershell
& $py -m src.urbanchange train --config configs/smoke.json --resume results/smoke_changeformer_cpu/last.pt --max-updates 12
```

Run được bàn giao đã có 11 cập nhật sau lần kiểm chứng resume. Lệnh trên
tăng trần lên 12; lệnh trần bằng số bước hiện tại sẽ không cập nhật thêm.

## Phân tích báo nhầm và chọn ngưỡng trên validation

Đã có lệnh `tune-threshold`: suy luận FP32 trên val, quét ngưỡng từ0.05 đến0.95,
cộng TP/FP/FN trên toàn bộ pixel gốc rồi chọn F1 lớp1 cao nhất. Ngưỡng0.5 luôn
có mặt để so sánh. Công cụ xuất CSV/JSON, đường Precision/Recall/F1/IoU và hình
trước/sau/nhãn/dự đoán/overlay/FP-FN cho các ảnh có nhiều FP nhất.

Chạy đầy đủ500ảnh val khi sẵn sàng; đây không phải lệnh smoke:

```powershell
python -m src.urbanchange tune-threshold --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --output results/changeformer_improved_threshold_fullval
```

Thêm `--limit 3` và chọn thư mục output khác để kiểm tra nhanh. File ngưỡng từ
tập con được đánh dấu provisional và bị từ chối khi dùng `--threshold-file`.
Ngưỡng từ toàn bộ val được gắn SHA256 checkpoint và mean/std/patch size; nếu
best.pt thay đổi phải quét lại. Khi áp dụng file ngưỡng, suy luận dùng FP32 như
lúc chọn ngưỡng. Không chọn ngưỡng theo test hoặc riêng từng ảnh.

```powershell
python -m src.urbanchange predict --config configs/changeformer_improved.json --checkpoint results/changeformer_improved_seed2026/best.pt --threshold-file results/changeformer_improved_threshold_fullval/threshold.json --before data/S2Looking/val/Image1/1001.png --after data/S2Looking/val/Image2/1001.png --output results/predict_calibrated_1001
```

`evaluate` và `demo` cũng nhận `--threshold-file` hoặc `--threshold <số>`.
Quy tắc lớp1 là `p(change) > threshold`; bằng ngưỡng thuộc lớp0. Không bảo đảm
ngưỡng cao hơn hoặc tiền xử lý bổ sung sẽ tăng F1; cần đọc số liệu thật trên val.

Thí nghiệm CE `[1,2]` đã tách riêng, còn crop/Dice/LR/split/seed giữ như run
improved. Khởi tạo lại từ checkpoint LEVIR, optimizer mới, output mới:

```powershell
python src/urbanchange/train.py --config configs/changeformer_precision_ce2.json
```

Không resume checkpoint `[1,4]` với cấu hình `[1,2]`. Mặc định khi chạy train.py
không có `--config` vẫn là run improved cũ. Chi tiết, phạm vi smoke và các lệnh
evaluate/demo: [hướng dẫn chọn ngưỡng](report/threshold_improvement.md).

## ChangeFormer binary trên S2Looking_small bằng label/

Dataset `data/S2Looking_small` có800train/100val/200test. Config chỉ đọc
Image1/Image2/label; mask label0/255 trên đĩa được giải mã thành nhãn0/1, n_class=2.
Không phân biệt xây mới/phá dỡ. Các ảnh vẫn là hai thời điểm trước/sau.

```powershell
python src/urbanchange/train.py --config configs/changeformer_s2looking_small_label_train.json
```

Run riêng ở `results/changeformer_s2looking_small_label_seed2026`,100epoch,
batch1/patch256/CE/AdamW1e-4/cosine. Khởi tạo strict từ best.pt của run LEVIR
đã có, tạo optimizer mới; không resume run S2Looking cũ. Mỗi epoch800batch train
và1600patch val. Resume đúng run này:

```powershell
python src/urbanchange/train.py --config results/changeformer_s2looking_small_label_seed2026/config.json --resume results/changeformer_s2looking_small_label_seed2026/last.pt
```

Chi tiết audit, nguồn trọng số và phạm vi smoke:
[S2Looking_small label binary](report/s2looking_small_label_training.md).

## Train với LEVIR-CD đã giải nén

Dataset hiện ở `data/LEVIR_CD/{train,val,test}/{A,B,label}`:445cặp train,
64val,128test. LEVIR dùng trực tiếp một mask grayscale `label`: giá trị >=128
thành1, dưới128 thành0; mask vốn0/1 được giữ nguyên. Cách này xử lý cả pixel156/254
có trong dữ liệu, không sửa file gốc. Không cần tạo mặt nạ xây mới/phá dỡ.
`BIT_LEVIR`, `PAM-pretrain` và
metadata nằm ngoài split được bỏ qua.

Chạy trong terminal VS Code tại thư mục gốc dự án, env changeformer:

```powershell
python src/urbanchange/train.py --config configs/changeformer_levir_train.json
```

Run mới: `results/changeformer_levir_seed2026`. Cấu hình V6 khởi tạo ngẫu nhiên,
CE không trọng số, patch256, batch1, workers0, AMP, AdamW1e-4,100epoch. Mỗi epoch
có445batch train và1024patch validation. Chọn best bằng F1 lớp thay đổi trên val.
Không nạp các checkpoint LEVIR/BIT/PAM sẵn có vào baseline này.

Resume đúng run đã lưu:

```powershell
python src/urbanchange/train.py --config results/changeformer_levir_seed2026/config.json --resume results/changeformer_levir_seed2026/last.pt
```

Phải chỉ rõ config LEVIR: chạy train.py không có `--config` vẫn dùng mặc định S2.
Run đã tồn tại sẽ không bị ghi đè. Config LEVIR kiểm tra tối thiểu2GiB trống trước
khi tạo run vì có last/best và file checkpoint tạm. Chi tiết audit, batch, smoke,
đánh giá và kiểm chứng thực tế: [hướng dẫn LEVIR](report/levir_training.md).

## U-Net Early Fusion trên LEVIR-CD

Dùng cùng Dataset/nhãn/crop/loss và bộ đánh giá với ChangeFormer. U-Net ghép
hai ảnhRGB thành6kênh và trả2logits, khởi tạo ngẫu nhiên. Config riêng giữ cùng
batch1/patch256/100epoch/seed2026/CE/AdamW1e-4/cosine như run ChangeFormer LEVIR.

```powershell
python src/urbanchange/train.py --config configs/unet_levir_train.json
```

Kết quả riêng ở `results/unet_levir_seed2026`. Vẫn gọi train.py vì dùng chung
trainer; file config chọn U-Net. Resume:

```powershell
python src/urbanchange/train.py --config results/unet_levir_seed2026/config.json --resume results/unet_levir_seed2026/last.pt
```

Hướng dẫn eval/demo, cấu trúc baseline và phạm vi smoke:
[U-Net LEVIR](report/unet_levir_training.md).

## Pretrained khác với resume

Cấu hình baseline và U-Net vẫn **khởi tạo ngẫu nhiên**. Entrypoint ChangeFormer
mới dùng checkpoint LEVIR sẵn có, không tự tải trọng số qua mạng:
`ChangeFormer/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt`: đã nạp strict
373/373 entries, không thiếu/sai kích thước. Nguồn tải binary chưa được
xác minh độc lập; xem [báo cáo nguồn và SHA-256](report/model_integration.md).
Metric lưu trong checkpoint LEVIR không phải kết quả của đồ án này.

Resume run cũ cần chỉ rõ config đã lưu của run đó, vì mặc định mới có loss
và cách lấy crop khác:

```powershell
python src/urbanchange/train.py --config results/changeformer_s2looking_4/config.json --resume results/changeformer_s2looking_4/last.pt
```

Các trường mới bị thiếu trong checkpoint cũ được bổ sung bằng mặc định
CE/crop ngẫu nhiên; không tự chuyển run cũ sang objective mới khi resume.

Muốn bắt đầu thí nghiệm transfer mới, sao chép cấu hình train, đổi
`train.run_dir`, đặt `train.pretrained` thành đường dẫn đó và ghi
`train.pretrained_source`. Không thêm `--resume`. Loader xuất
`pretrained_load.json`, ghi wrapper/prefix, từng key nạp/thiếu/dư/sai shape;
mặc định yêu cầu tương thích hoàn toàn. `allow_partial_pretrained=true`
chỉ dành cho thí nghiệm encoder được lựa chọn rõ; không bỏ qua shape mismatch,
key mơ hồ hay trường hợp không nạp được key nào.

## Đánh giá ảnh gốc và dự đoán không nhãn

Các lệnh hữu hạn đã chuẩn bị cho checkpoint smoke (F1 thấp là điều dự kiến
của mô hình mới chạy 10 bước; không dùng làm kết quả chương thực nghiệm):

```powershell
& $py -m src.urbanchange evaluate --config configs/smoke.json --output results/smoke_eval_repeat
& $py -m src.urbanchange predict --config configs/smoke.json --before data/S2Looking/train/Image1/1.png --after data/S2Looking/train/Image2/1.png --output results/predict_repeat
```

Đánh giá đầy đủ khi đã huấn luyện xong và cố định cấu hình:

```powershell
& $py -m src.urbanchange evaluate --config configs/changeformer_eval.json --split val --output results/changeformer_val_full
& $py -m src.urbanchange evaluate --config configs/changeformer_eval.json --split test --output results/changeformer_test_final
```

Một cặp được đọc ở độ phân giải gốc, cắt lưới cố định, dự đoán rồi ghép
bằng tọa độ. Mỗi pixel gốc chỉ tính một lần. Cộng TP/FP/FN/TN trước khi
tính precision, recall, F1, IoU của lớp thay đổi; mọi tỉ số có mẫu số 0
quy ước bằng 0. Ví dụ TP=FP=FN=TN=1 cho P=R=F1=0.5, IoU=1/3.

Xuất `metrics.json`, CSV từng ảnh và dòng tổng, `weight_load.json`, cấu
hình suy luận; mask PNG 0/255 cho mọi cặp. `save_limit` giới hạn hình minh
họa để tiết kiệm SSD. Hình có before/after/GT/prediction/overlay và bản đồ
TP xanh lá, FP đỏ, FN xanh dương, TN đen kèm chú giải. Những màu này thể
hiện loại dự đoán, không tạo thêm lớp nhãn giám sát.

`predict` không cần nhãn, dùng chung chuẩn hóa và ghép patch, xuất mask,
overlay và `prediction.json`. Tỷ lệ được báo là số pixel dự đoán thay đổi
chia số pixel ảnh gốc; không quy đổi diện tích nếu thiếu thông tin địa lý.
Output chứa tệp sẽ bị từ chối để tránh ghi đè kết quả cũ; chọn tên mới.

## U-Net đối chứng

```powershell
& $py -m src.urbanchange train --config configs/unet_smoke.json --run-dir results/unet_smoke_repeat
& $py -m src.urbanchange train --config configs/unet_train.json
& $py -m src.urbanchange evaluate --config configs/unet_train.json --split val --output results/unet_val_full
```

U-Net nối hai ảnh theo kênh thành 6 kênh, xuất 2 logits, dùng GroupNorm
và khởi tạo từ đầu. Dataset, crop, loss, val selection và evaluator dùng
chung. Đây là baseline tự triển khai, không gán nguồn pretrained giả.
So sánh chính dùng cùng split/seed/budget/tiền xử lý; nếu ChangeFormer dùng
transfer LEVIR còn U-Net random, phải ghi rõ khác biệt và tách thí nghiệm.
Chỉ tạo bảng và biểu đồ từ history/metrics của các lần chạy thực tế.
Cấu hình `unet_smoke.json` đã chạy thành công 2 cập nhật trên CPU và đánh
giá một ảnh val; đây là kiểm tra tích hợp, không phải phép so sánh chất lượng.

## Demo cục bộ

```powershell
& $py -m src.urbanchange demo --config configs/smoke.json --checkpoint results/smoke_changeformer_cpu/best.pt --port 8501
```

Mở `http://127.0.0.1:8501`, chọn hai ảnh đã căn chỉnh, nhập/chọn đường dẫn
checkpoint `.pt` cục bộ, chạy dự đoán. Xem hai ảnh, mask, overlay, tỷ lệ
pixel thay đổi và tải PNG 0/255 ở kích thước gốc. Demo bind localhost,
xử lý tuần tự, cache một mô hình; ảnh tải lên chỉ nằm trong bộ nhớ.
Giới hạn hai ảnh tổng 24 MiB và tối đa 16 triệu pixel mỗi ảnh.
Checkpoint PyTorch 1.10 dùng pickle: chỉ chọn tệp từ nguồn tin cậy.
`Ctrl+C` dừng server. Endpoint `/health` kiểm tra server mà chưa nạp model.

## Tài liệu và bước tiếp theo

Đọc [khảo sát dữ liệu](report/data_recon.md),
[tích hợp mô hình](report/model_integration.md),
[kế hoạch/quyết định](report/implementation_plan.md) và
[kiểm chứng thực tế cùng giới hạn](report/verification.md).

Tiếp theo: giải phóng bộ nhớ Windows, chạy lại smoke CUDA hữu hạn;
nếu thành công thì kiểm tra một batch, chọn khởi tạo random hay transfer,
đặt run_dir mới và chạy `configs/changeformer_train.json`. Giữ test để
đánh giá cuối sau khi khóa cấu hình. Dữ liệu hiện đã ở đúng vị trí, không
cần tải hoặc nhân đôi patch.

Tham chiếu kiến trúc và dữ liệu: [ChangeFormer repository](https://github.com/wgcban/ChangeFormer),
[paper ChangeFormer](https://arxiv.org/abs/2201.01293),
[S2Looking repository](https://github.com/S2Looking/Dataset),
[paper S2Looking](https://www.mdpi.com/2072-4292/13/24/5094).
# do_an_tot_nghiep

## FCN–ResNet-50 Early Fusion trên LEVIR-CD

Baseline `fcn_resnet50_ef` dùng FCN–ResNet-50 của torchvision 0.11.2, nối hai
ảnh RGB thành 6 kênh và trả 2 logits ở độ phân giải đầu vào. Khởi tạo ngẫu
nhiên cả backbone và head, không tự tải pretrained; không dùng nhánh phụ.
Đây là biến thể FCN–ResNet-50 Early Fusion, không phải FCN-8s dùng VGG của
bài báo gốc. Giữ BatchNorm của torchvision và cùng Dataset/nhãn/crop/loss,
batch1/patch256/100epoch/seed2026/AdamW1e-4/cosine với hai baseline trước.

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
python src/urbanchange/train.py --config configs/fcn_levir_train.json
```

Kết quả riêng: `results/fcn_resnet50_levir_seed2026`. Chạy mới với tên khác
bằng `--run-dir results/fcn_resnet50_levir_seed2026_run2`. Resume đúng run:

```powershell
python src/urbanchange/train.py --config results/fcn_resnet50_levir_seed2026/config.json --resume results/fcn_resnet50_levir_seed2026/last.pt
```

Smoke hữu hạn dùng `configs/fcn_levir_smoke.json`: 12 cặp train thật, một cặp
validation và tối đa 10 cập nhật; không phải kết quả chất lượng mô hình.
Có cấu hình CPU riêng `configs/fcn_levir_smoke_cpu.json`, kết quả tại
`results/smoke_fcn_levir_cpu`. Bốn contract test FCN trên CPU đã đạt; smoke
CPU đã hoàn thành 10 cập nhật trên dữ liệu thật, lưu checkpoint và resume
thành công lên 11 cập nhật. Bộ kiểm thử chung phát hiện 111 test: 108 đạt,
3 bỏ qua vì cần CUDA. Đánh giá độc lập và dự đoán trên một ảnh val gốc đã
khớp mask; backend demo đã kiểm tra padding/cắt lại kích thước với crop ảnh
thật. Chưa kiểm thử giao diện trình duyệt hoặc GPU/AMP FCN khi GPU đang được
lượt train khác sử dụng. Không tự khởi chạy train dài hoặc đánh giá toàn bộ
test trong phiên triển khai. Số tham số đã kiểm chứng: **32.956.674**.

Bằng chứng chi tiết:
[verification.json](results/smoke_fcn_levir_cpu/verification.json).

Kiến trúc, nguồn, điều kiện so sánh, các lệnh eval/predict/demo/vẽ log và trạng
thái kiểm chứng: [FCN LEVIR](report/fcn_levir_training.md).
