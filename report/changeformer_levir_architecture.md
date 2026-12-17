# Kiến trúc ChangeFormerV6 cho LEVIR-CD

Sơ đồ mô tả implementation thực tế của dự án, với `embed_dim=256`, patch
256×256 và hai lớp đầu ra. Nó thể hiện một lần xử lý một cặp patch; số lượng
patch/batch và cách ghép ảnh gốc thuộc pipeline dữ liệu/suy luận.

![ChangeFormerV6 cho LEVIR-CD](../figures/changeformer_levir_architecture/changeformer_v6_levir_architecture.png)

- [SVG có thể chỉnh sửa](../figures/changeformer_levir_architecture/changeformer_v6_levir_architecture.svg)
- [PDF dạng vector](../figures/changeformer_levir_architecture/changeformer_v6_levir_architecture.pdf)
- [Thông số và nguồn ảnh minh họa](../figures/changeformer_levir_architecture/architecture.json)
- [Script tái tạo](../scripts/draw_changeformer_architecture.py)

## Chú thích có thể dùng trong báo cáo

**Kiến trúc ChangeFormerV6 cho phát hiện thay đổi công trình trên LEVIR-CD.**
Hai ảnh RGB tại hai thời điểm được chuẩn hóa và đưa qua encoder Transformer
phân cấp dùng chung trọng số. Tại mỗi mức, đặc trưng của từng ảnh được chiếu
về 256 kênh bằng cùng một phép chiếu tuyến tính, nối theo chiều kênh và xử lý
bằng khối convolution học khác biệt. Các đặc trưng khác biệt được kết hợp từ
mức thô đến mức tinh, sau đó đưa về cùng kích thước để hợp nhất đa mức.
Hai khối upsampling bằng transposed convolution và residual block khôi phục
độ phân giải 256×256; convolution cuối sinh hai kênh logits. Cross entropy
được áp dụng lên logits cuối và nhãn chỉ số lớp. Khi suy luận, chọn lớp có
logit lớn nhất để thu mask nhị phân: 0 là không thay đổi công trình, 1 là
có thay đổi công trình.

## Luồng và kích thước

Quy ước tensor `[B,C,H,W]`; chữ B trong công thức tensor là batch size, khác
với ký hiệu ảnh B. A và B là hai tensor RGB riêng `[B,3,256,256]`.
Chuẩn hóa từng kênh: `(x/255 - 0.5) / 0.5`.

| Stage | Đặc trưng của mỗi ảnh | Transformer blocks | Attention heads | SR | Overlap patch convolution |
|---|---|---:|---:|---:|---|
| 1 | `[B,64,64,64]` | 3 | 1 | 8 | 7×7, stride 4, padding 3 |
| 2 | `[B,128,32,32]` | 3 | 2 | 4 | 7×7, stride 2, padding 3 |
| 3 | `[B,320,16,16]` | 4 | 4 | 2 | 7×7, stride 2, padding 3 |
| 4 | `[B,512,8,8]` | 3 | 8 | 1 | 7×7, stride 2, padding 3 |

Encoder được gọi riêng cho hai thời điểm bằng cùng instance `Tenc_x2`.
Mỗi Transformer block gồm nhánh LayerNorm/self-attention/residual và nhánh
LayerNorm/Mix-FFN/residual; Mix-FFN có convolution depthwise 3×3 và tỷ lệ
mở rộng kênh 4. SR là tỷ lệ giảm không gian trong attention theo implementation.

Với i từ 1 đến 4, cùng MLP_i chiếu F_i(A), F_i(B) từ C_i về 256 kênh.
Nối hai kết quả theo kênh tạo 512 kênh. `conv_diff_i` gồm:

```text
Conv3×3(512→256) → ReLU → BatchNorm
→ Conv3×3(256→256) → ReLU → delta_i
```

Sau đó decoder kết hợp các mức:

```text
D4 = delta4                          [B,256, 8, 8]
D3 = delta3 + Bilinear×2(D4)          [B,256,16,16]
D2 = delta2 + Bilinear×2(D3)          [B,256,32,32]
D1 = delta1 + Bilinear×2(D2)          [B,256,64,64]

Concat[Resize(D4), Resize(D3), Resize(D2), D1]
                                    [B,1024,64,64]
Conv1×1(1024→256) + BatchNorm         [B,256,64,64]
Deconv4×4,s=2,p=1 + ResidualBlock     [B,256,128,128]
Deconv4×4,s=2,p=1 + ResidualBlock     [B,256,256,256]
Conv3×3(256→2)                       [B,2,256,256]
```

Các phép Resize trong fusion dùng bilinear về 64×64. ResidualBlock trong
nhánh khôi phục thực hiện `x + 0.1 * Conv3×3(ReLU(Conv3×3(x)))`.

Implementation upstream còn tính bốn đầu ra phụ có shape `[B,2,8,8]`,
`[B,2,16,16]`, `[B,2,32,32]`, `[B,2,64,64]`.
Adapter chỉ trả `outputs[-1]`, nên các đầu phụ không tham gia loss của dự án.
Hai kênh logits cuối là lớp không đổi và lớp thay đổi; `decoder_softmax=False`.
Mask giám sát là `long [B,256,256]` với giá trị 0/1. Loss nhận logits trực tiếp;
`valid` loại pixel padding. Với LEVIR-CD 1024×1024 và patch 256 không cần padding.

Argmax là cách chọn lớp trong validation. Module suy luận độc lập tính softmax
để lấy xác suất lớp 1 rồi so với threshold; threshold mặc định 0.5 tương đương
argmax (khi hai logits bằng nhau đều chọn lớp 0). Nếu người dùng đổi threshold,
mask của module suy luận sẽ theo threshold đó.

## Nguồn đối chiếu

- [Cấu hình LEVIR-CD](../configs/changeformer_levir_train.json).
- [Adapter chọn logits cuối](../src/urbanchange/models.py).
- [EncoderTransformer_v3, DecoderTransformer_v3 và ChangeFormerV6](../ChangeFormer/models/ChangeFormer.py).
- [ResidualBlock và transposed convolution](../ChangeFormer/models/ChangeFormerBaseNetworks.py).
- [Chuẩn hóa và giải mã nhãn](../src/urbanchange/data.py).
- [Loss](../src/urbanchange/losses.py), [validation](../src/urbanchange/train.py)
  và [suy luận](../src/urbanchange/inference.py).
- Bandara và Patel, [A Transformer-Based Siamese Network for Change Detection](https://arxiv.org/abs/2201.01293), IGARSS 2022;
  [repository chính thức](https://github.com/wgcban/ChangeFormer).

Sơ đồ theo code V6, bao gồm MLP trước khối khác biệt và các kết nối cộng từ
thô đến tinh. Các comment/metadata upstream ghi stride `[2,4,8,16]` đã cũ;
stride thực tế là `[4,8,16,32]`. Cả bốn patch convolution trong V6 này đều 7×7.

## Tái tạo trong PowerShell

```powershell
Set-Location D:\Code\do_an_tot_nghiep
conda activate D:\Code\envs\changeformer
python scripts\draw_changeformer_architecture.py
```

Script dùng Matplotlib/Pillow, không import Torch và không chạy mô hình.
Nó đọc trực tiếp các hằng số stage bằng AST, kiểm tra chữ nằm trong các node,
và xuất PNG/SVG/PDF cùng JSON lưu thông số, crop minh họa và SHA256 source model.
Ảnh A/B và nhãn là crop thật từ cùng cặp `val_1`, tọa độ `(y,x,h,w)=(0,512,256,256)`.
Crop nhiều foreground nhất trong lưới chỉ được chọn để minh họa trong sơ đồ;
đây không phải thay đổi chính sách lấy crop của Dataset. Không có kết quả
dự đoán hoặc số liệu đánh giá được tạo ra trong thao tác vẽ kiến trúc.
