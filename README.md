# ReSkipFuse: cải tiến CDDFuse để hợp nhất ảnh y tế đa phương thức

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Academic-orange.svg)](#8-giấy-phép-và-trích-dẫn)

Hợp nhất ảnh y tế là ghép ảnh MRI não với ảnh CT, PET hoặc SPECT của cùng một bệnh nhân thành một ảnh, giữ thông tin của cả hai. Kho này chứa mã nguồn, bảng điểm và báo cáo của hai giai đoạn nghiên cứu cải tiến [CDDFuse](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) (CVPR 2023).

![Ví dụ hợp nhất ảnh y tế đa phương thức](docs/figures/fig1_mif_examples.png)

| Giai đoạn | Mô hình | Thay đổi so với CDDFuse | Vượt CDDFuse |
|---|---|---|---|
| 2, tháng 12/2026 | [**ReSkipFuse**](#1-reskipfuse) | Giữ cố định CDDFuse, thêm mô-đun tinh chỉnh 4 lớp tích chập và hàm mục tiêu mới | **24/24** trường hợp |
| 1, đồ án tốt nghiệp | [CDDFuse-AG](#2-cddfuse-ag) | Thay phép cộng ở tầng hợp nhất bằng quy tắc WAvg và SML | 13/24 trường hợp |

Một *trường hợp* là một chỉ số trên một cặp phương thức: 8 chỉ số × 3 cặp (MRI ghép với CT, PET, SPECT) = 24. Hai mô hình được đánh giá trên cùng 68 ảnh kiểm thử.

**Đọc thêm:** [báo cáo đầy đủ (PDF, 23 trang)](docs/reports/BAO_CAO_ReSkipFuse.pdf) · [bảng điểm từng ảnh](results_v2/phase2/README.md) · [báo cáo đồ án](report_latex/main.pdf)

---

## 1. ReSkipFuse

### 1.1. Phương pháp

Bộ giải mã của CDDFuse có sẵn một kết nối tắt cộng ảnh nguồn vào đầu ra, nhưng kết nối này bị tắt đối với ảnh y tế. Thông tin mất ở các tầng trước vì thế không được khôi phục. ReSkipFuse (*Restored-Skip Fusion*) khôi phục kết nối tắt và thay hệ số cố định bằng một mô-đun tự học lượng cần thêm ở từng điểm ảnh.

![Kiến trúc của ReSkipFuse](docs/figures/refine_kien_truc.svg)

1. CDDFuse giữ cố định, tạo ảnh hợp nhất ban đầu $F_0$.
2. Mô-đun tinh chỉnh (4 lớp tích chập 3×3, 64 nghìn tham số, bằng 5% CDDFuse) nhận ảnh MRI, ảnh CT/PET/SPECT và $F_0$, rồi dự đoán phần dư $U$ cho từng điểm ảnh.
3. Ảnh cuối là $F = \sigma(\sigma^{-1}(F_0) + U)$. Khi bắt đầu huấn luyện $U = 0$ nên $F$ trùng với $F_0$; mô-đun chỉ học phần chênh lệch so với CDDFuse.
4. Hàm mục tiêu luôn ưu tiên chỉ số đang cải thiện ít nhất so với CDDFuse. Hai ràng buộc giữ cho thành phần giả (NABF) và nhiễu bàn cờ không cao hơn CDDFuse.

### 1.2. Kết quả trên tập kiểm thử

Bảng dưới là kết quả của mô hình dùng chung, tức một bộ trọng số cho cả ba cặp phương thức. Tập kiểm thử gồm 68 ảnh và chỉ được đánh giá một lần, sau khi đã chốt thiết kế. Mỗi ảnh được xử lý bằng mô hình không huấn luyện trên bệnh nhân đó. Mỗi ô ghi CDDFuse → ReSkipFuse; mọi chỉ số đều càng cao càng tốt (ý nghĩa từng chỉ số ở Bảng 2 của báo cáo).

| Chỉ số | MRI-CT, 22 ảnh | MRI-PET, 24 ảnh | MRI-SPECT, 22 ảnh |
|---|---|---|---|
| EN | 4,71 → 4,74 (+0,7%) | 5,63 → 5,66 (+0,4%) | 5,13 → 5,15 (+0,4%) |
| SD | 80,93 → 83,11 (+2,7%) | 87,81 → 89,13 (+1,5%) | 59,72 → 61,20 (+2,5%) |
| SF | 36,87 → 37,51 (+1,7%) | 34,58 → 35,30 (+2,1%) | 22,10 → 22,45 (+1,6%) |
| MI | 2,133 → 2,265 (+6,2%) | 2,539 → 2,625 (+3,4%) | 3,070 → 3,157 (+2,8%) |
| SCD | 1,464 → 1,513 (+3,4%) | 1,477 → 1,567 (+6,1%) | 0,957 → 1,351 (+41,1%) |
| VIF | 0,516 → 0,563 (+9,0%) | 0,749 → 0,770 (+2,9%) | 0,902 → 0,929 (+3,0%) |
| Qabf | 0,609 → 0,631 (+3,5%) | 0,723 → 0,740 (+2,3%) | 0,755 → 0,760 (+0,7%) |
| SSIM | 1,473 → 1,476 (+0,2%) | 1,411 → 1,415 (+0,2%) | 1,421 → 1,428 (+0,5%) |
| **Trung bình** | **+3,4%** | **+2,4%** | **+6,6%** |

- **Mức cải thiện không đồng đều:** rõ ở MI, SCD, VIF; vừa phải ở SD, SF, Qabf; dưới 1% ở EN và SSIM, vì hai chỉ số này đã gần cận trên. SCD của SPECT tăng nhiều một phần vì giá trị ban đầu thấp.
- **Kiểm định chéo theo bệnh nhân** (3 fold, mỗi fold 3 hạt giống ngẫu nhiên): cả 9 lần huấn luyện đều vượt CDDFuse ở 24/24 trường hợp.
- **Trên 136 ảnh của bài báo CDDFuse:** vượt ở 24/24 trường hợp.
- **12 chỉ số độc lập, không dùng khi huấn luyện:** cao hơn CDDFuse ở 22/36 trường hợp.

![Ảnh hợp nhất của CDDFuse và ReSkipFuse](docs/figures/reskipfuse_vi_du.png)

*Mỗi cặp phương thức lấy ảnh kiểm thử có mức cải thiện gần trung vị nhất, không chọn ảnh đẹp nhất. Cột cuối: đỏ là vùng sáng hơn CDDFuse, xanh là vùng tối hơn, tính bằng mức xám (thang 0–255). Mức thay đổi trung bình chỉ vài mức xám nên khó nhận ra bằng mắt thường.*

### 1.3. Hai cấu hình

| Cấu hình | Trọng số cho CT, PET, SPECT | Trung bình 8 chỉ số ở CT, PET, SPECT | Vượt CDDFuse |
|---|---|---|---|
| **Mô hình dùng chung** (mặc định) | `refine-clean48` cho cả ba | +3,4%, +2,4%, +6,6% | **24/24** |
| Cấu hình chuyên biệt | `refine-ct48`, `refine-petmore48`, `refine-clean48` | +4,9%, +2,6%, +6,6% | 23/24 (SSIM của CT −0,2%) |

Trong cấu hình chuyên biệt, CT và PET có mô hình riêng; mô hình PET được huấn luyện bổ sung bằng dữ liệu công khai ngoài bộ Harvard. SPECT dùng mô hình dùng chung.

### 1.4. Nghiên cứu loại bỏ thành phần

| Thay đổi | Vượt CDDFuse (/24) |
|---|---:|
| **Cấu hình đầy đủ** | **24** |
| Bỏ mô-đun, huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới | 22 |
| Mô-đun chỉ nhận ảnh CDDFuse, không nhận ảnh nguồn | 21 |
| Cộng ảnh nguồn với hệ số cố định (tốt nhất trong 80 cấu hình) | 15 |
| Tối ưu trung bình các chỉ số, không ưu tiên chỉ số cải thiện ít nhất | 14 |
| Dùng hàm mất mát gốc của CDDFuse | 10 |

*Đo trên tập kiểm định của fold 1; riêng dòng thứ hai gộp fold 1 và 2, nơi cấu hình đầy đủ cũng đạt 24.*

Phần lớn mức cải thiện đến từ hàm mục tiêu mới. Mô-đun tinh chỉnh giúp đạt mức đó với chi phí huấn luyện thấp hơn.

### 1.5. So với các phương pháp khác

Số trường hợp vượt CDDFuse trên cùng 68 ảnh: CMMDL 13/24; FILM và MFS-Fusion 12/24; GeSeNet 9/24; EMMA và MMIF-INet 8/24; ReFusion 7/24; GIFNet và MATR 5/24. Các phương pháp này không được tối ưu theo 8 chỉ số đánh giá, còn ReSkipFuse thì có, nên phép so sánh có lợi cho ReSkipFuse. Danh sách đầy đủ ở mục 9 của báo cáo.

### 1.6. Giới hạn

- **Chưa có đánh giá lâm sàng.** Chỉ số cao hơn chưa chứng minh ảnh có ích hơn khi chẩn đoán.
- **Hàm mục tiêu trùng với chỉ số đánh giá.** Kết quả cần được đọc kèm 12 chỉ số độc lập ở trên.
- **Bệnh nhân ngoài bộ Harvard:** mô hình dùng chung đạt tiêu chí ở CT (29 người) nhưng không đạt ở PET (37 người). Mô hình PET chuyên biệt vượt CDDFuse ở 8/8 chỉ số trên 20 người của một cơ sở không có trong tập huấn luyện. SPECT chưa kiểm định được vì chưa tìm thấy bộ dữ liệu công khai nào.
- **Chi tiết yếu trên CT giảm nhẹ:** độ dốc trung bình (AG) thấp hơn CDDFuse 4,5%.

---

## 2. CDDFuse-AG

Mô hình của đồ án tốt nghiệp. Phép cộng ở tầng hợp nhất của CDDFuse được thay bằng hai quy tắc khác nhau cho hai nhánh, chỉ thêm 4.161 tham số (khoảng 0,35%).

| Nhánh | CDDFuse | CDDFuse-AG | Lý do |
|---|---|---|---|
| Base (tần số thấp) | $f_V + f_I$ | **WAvg**: trung bình có trọng số học được | Hai ảnh có nội dung tương quan cao, nên lấy trung bình |
| Detail (tần số cao) | $f_V + f_I$ | **SML**: lựa chọn theo độ sắc nét cục bộ | Hai ảnh bổ trợ nhau, nên ưu tiên vùng sắc nét hơn |

![Kiến trúc CDDFuse-AG](docs/figures/fusion_diagram_cddag.png)

![Nguyên lý bất đối xứng](docs/figures/fig_asymmetric_principle.png)

Công thức theo mã nguồn, trong [base_rules.py](models/MMIF-CDDFuse/variants/base_rules.py) và [detail_rules.py](models/MMIF-CDDFuse/variants/detail_rules.py):

```
WAvg    α = σ(θ)                                        1 tham số, khởi tạo θ = 0
        R(a, b) = 2·(α·a + (1 − α)·b)

SML     ML(f) = |2f − f_trái − f_phải| + |2f − f_trên − f_dưới|
        S(f)  = trung bình của ML(f) trong cửa sổ 5×5
        w     = σ(Conv1×1(S(a) − S(b)))                 4.160 tham số, khởi tạo bằng 0
        R(a, b) = 2·(w ⊙ a + (1 − w) ⊙ b)
```

### 2.1. Kết quả

Bảng này đánh giá lại mô hình của đồ án theo quy trình đã sửa: bộ giải mã được cộng ảnh nguồn đúng như lúc huấn luyện. Vì vậy các số khác với báo cáo đồ án. Mỗi ô ghi CDDFuse → CDDFuse-AG, trên cùng 68 ảnh như mục 1.2.

| Chỉ số | MRI-CT | MRI-PET | MRI-SPECT |
|---|---|---|---|
| EN | 4,71 → 4,63 (−1,8%) | 5,63 → 5,51 (−2,2%) | 5,13 → 4,99 (−2,9%) |
| SD | 80,93 → 79,31 (−2,0%) | 87,81 → 84,26 (−4,0%) | 59,72 → 59,46 (−0,4%) |
| SF | 36,87 → 39,37 (+6,8%) | 34,58 → 34,63 (+0,1%) | 22,10 → 22,30 (+0,9%) |
| MI | 2,133 → 2,308 (+8,2%) | 2,539 → 2,784 (+9,7%) | 3,070 → 3,360 (+9,4%) |
| SCD | 1,464 → 1,360 (−7,1%) | 1,477 → 1,171 (−20,7%) | 0,957 → 0,909 (−5,0%) |
| VIF | 0,516 → 0,607 (+17,6%) | 0,749 → 0,814 (+8,8%) | 0,902 → 0,958 (+6,2%) |
| Qabf | 0,609 → 0,659 (+8,2%) | 0,723 → 0,772 (+6,8%) | 0,755 → 0,769 (+1,8%) |
| SSIM | 1,473 → 1,441 (−2,2%) | 1,411 → 1,371 (−2,9%) | 1,421 → 1,422 (+0,1%) |
| **Vượt CDDFuse** | 4/8 | 4/8 | 5/8 |

CDDFuse-AG cao hơn CDDFuse rõ rệt ở MI, VIF và Qabf, đổi lại thấp hơn ở EN, SD và SCD. Mô hình này được huấn luyện trên những lát cắt khác của chính các bệnh nhân trong tập kiểm thử, nên kết quả hơi lạc quan so với bệnh nhân mới.

### 2.2. Khảo sát quy tắc hợp nhất

Đồ án khảo sát 13 quy tắc theo ba giai đoạn:

| Giai đoạn | Quy tắc được thử | Quy tắc được chọn |
|---|---|---|
| 1. Nhánh Base (Detail giữ phép cộng) | WAvg, L1-norm, VSM, Local Energy, Local Entropy | WAvg |
| 2. Nhánh Detail (Base giữ phép cộng) | SML, SF, Max-Abs, Gated, PCNN, L1-norm, Local Energy, Saliency | SML, L1-norm, Gated |
| 3. Kết hợp | WAvg ghép với SML, L1-norm hoặc Gated | **WAvg + SML** |

Khi đánh giá lại theo quy trình đã sửa, tám cấu hình được huấn luyện cùng số epoch đều vượt CDDFuse ở 11–13/24 trường hợp, nên chưa đủ cơ sở để kết luận quy tắc nào tốt nhất.

<details>
<summary><b>Ảnh hợp nhất trong báo cáo đồ án</b></summary>

Các ảnh này được tạo theo quy trình cũ. CDDFuse trong hình là bản tự huấn luyện lại trên bộ Harvard.

**MRI-CT**

![So sánh ảnh hợp nhất MRI-CT](docs/figures/fig_visual_comparison.png)

**MRI-PET**

![So sánh ảnh hợp nhất MRI-PET](docs/figures/fig_visual_comparison_pet.png)

**MRI-SPECT**

![So sánh ảnh hợp nhất MRI-SPECT](docs/figures/fig_visual_comparison_spect.png)

</details>

---

## 3. Cài đặt

ReSkipFuse được huấn luyện trên Kaggle (PyTorch 2.11, GPU Tesla T4) và chạy lại trên máy cá nhân (PyTorch 2.1, Python 3.11). Lệnh dưới đây cài PyTorch 2.5.1 cho CUDA 12.1.

```bash
git clone https://github.com/kienvbhp872004/MMIF-CDDFuse-AG.git
cd MMIF-CDDFuse-AG
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**Dữ liệu.** Tải bộ ảnh Harvard từ [xianming-gu/Havard-Medical-Image-Fusion-Datasets](https://github.com/xianming-gu/Havard-Medical-Image-Fusion-Datasets), giải nén vào thư mục gốc của kho, rồi chép phần `test` sang `data/test_split`:

```
Havard-Medical-Image-Fusion-Datasets-main/Havard-Medical-Image-Fusion-Datasets-main/MyDatasets/
├── CT-MRI/{train,test}/{CT,MRI}/*.png            160 cặp huấn luyện, 24 cặp kiểm thử
├── PET-MRI/{train,test}/{PET,MRI}/*.png          245 cặp huấn luyện, 24 cặp kiểm thử
└── SPECT-MRI/{train,test}/{SPECT,MRI}/*.png      333 cặp huấn luyện, 24 cặp kiểm thử

data/test_split/
├── CT-MRI/{CT,MRI}/*.png
├── PET-MRI/{PET,MRI}/*.png
└── SPECT-MRI/{SPECT,MRI}/*.png
```

Hai tên ảnh `21014` và `28011` có ở cả CT và SPECT nên không được tính trong bảng kết quả; vì vậy còn 68 ảnh thay vì 72.

**Trọng số CDDFuse.** Tải `CDDFuse_MIF.pth` từ [kho của tác giả](https://github.com/Zhaozixiang1228/MMIF-CDDFuse/tree/main/models) và đặt vào `models/MMIF-CDDFuse/models/`. Trọng số của ReSkipFuse và CDDFuse-AG không kèm trong kho; các lệnh ở mục 4 huấn luyện lại chúng.

---

## 4. Sử dụng

### 4.1. ReSkipFuse

Kiểm tra lại số liệu ở mục 1 từ bảng điểm có sẵn, không cần GPU, dữ liệu hay trọng số:

```bash
python models/MMIF-CDDFuse/module_r/final_report.py results_v2/phase2/module_r/test72_mo_mot_lan.csv --skip_ambiguous --cfg refine-clean48
python results_v2/phase2/dem_truong_hop.py
```

Huấn luyện mô hình dùng chung. Một lượt mất khoảng 1 giờ 35 phút khi chạy hai lượt cùng lúc trên một GPU Tesla T4.

```bash
DATA=Havard-Medical-Image-Fusion-Datasets-main/Havard-Medical-Image-Fusion-Datasets-main/MyDatasets
CDD=models/MMIF-CDDFuse/models/CDDFuse_MIF.pth
R=models/MMIF-CDDFuse/module_r
CHUNG="--data $DATA --pretrained $CDD --out runs --iters 20000 --width 48 --levels 1 --start f --t1 .01 --guard .01 --full"

for FOLD in 0 1 2; do
  python $R/refine.py --name refine-clean48 --fold $FOLD $CHUNG --w_alt .1
done
```

Huấn luyện mô hình chuyên biệt cho CT và PET. `data/ngoai_train` là dữ liệu ngoài, dựng bằng [build_set2.py](models/MMIF-CDDFuse/module_r/ngoai_harvard/build_set2.py).

```bash
for FOLD in 0 1 2; do
  python $R/refine.py --name refine-ct48 --fold $FOLD $CHUNG --w_alt 1 --only CT --per_modal 4 --avg --keep 1 \
      --aim 1.004 1.045 1.012 1.022 1.09 1.06 1.037 1.004 0
  python $R/refine.py --name refine-petmore48 --fold $FOLD $CHUNG --w_alt 1 --only PET --per_modal 4 --more data/ngoai_train
done
```

Đánh giá trên tập kiểm định (`--split dev`) hoặc tập kiểm thử (`--split test`):

```bash
python $R/evaluate_module_r.py --runs runs --configs official refine-clean48 --folds 0 1 2 --split dev --extra --pretrained $CDD --out dev.csv
python $R/final_report.py dev.csv --cfg refine-clean48
```

Hợp nhất một cặp ảnh, lưu ảnh so sánh và in 8 chỉ số:

```bash
python dev/demo_reskipfuse.py --modal CT --id 33017 --models runs
python dev/demo_reskipfuse.py --modal PET --mri mri.png --src pet.png --models runs      # hai ảnh 256×256 đã đăng ký với nhau
```

### 4.2. CDDFuse-AG

```bash
cd models/MMIF-CDDFuse
python dataprocessing_MIF.py                       # cắt 738 cặp ảnh huấn luyện thành mảnh 128×128
python train_asymmetric.py --variant AsymD-Comb-WAvg-SML --pretrained models/CDDFuse_MIF.pth \
    --num_phase1_epochs 5 --num_epochs 10 --batch 8 --amp

# Đánh giá CDDFuse-AG, rồi CDDFuse gốc
python evaluate_cddfuse.py --variant AsymD-Comb-WAvg-SML --modal CT --ckpt models/<trọng số vừa huấn luyện>.pth \
    --harvard_root ../../data/test_split --out_dir ../../results/CDDFuse-AG
python evaluate_cddfuse.py --modal CT --ckpt models/CDDFuse_MIF.pth \
    --harvard_root ../../data/test_split --out_dir ../../results/CDDFuse
```

---

## 5. Cấu trúc kho

```
├── models/
│   ├── MMIF-CDDFuse/
│   │   ├── net.py                 bộ mã hóa và bộ giải mã của CDDFuse
│   │   ├── module_r/              ReSkipFuse: mô-đun, hàm mục tiêu, huấn luyện, đánh giá
│   │   │   └── ngoai_harvard/     dựng dữ liệu ngoài từ SynthRAD2023 và OpenNeuro
│   │   ├── variants/              CDDFuse-AG: các quy tắc hợp nhất
│   │   ├── train_asymmetric.py    huấn luyện CDDFuse-AG
│   │   └── evaluate_cddfuse.py    đánh giá CDDFuse, CDDFuse-AG và ReSkipFuse
│   └── ...                        các phương pháp so sánh, phần lớn chỉ ghi phiên bản, không kèm mã nguồn
├── metric/                        các chỉ số đánh giá
├── results_v2/
│   ├── phase2/                    bảng điểm của ReSkipFuse
│   └── ...                        kết quả của đồ án và của các phương pháp so sánh
├── docs/                          báo cáo ReSkipFuse và hình vẽ
├── report_latex/                  báo cáo đồ án
├── paper_nckh/                    bài báo NCKH về CDDFuse-AG
├── presentation_latex/            slide bảo vệ đồ án
└── dev/                           chạy thử, phân tích, vẽ hình
```

---

## 6. Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Báo cáo ReSkipFuse](docs/reports/BAO_CAO_ReSkipFuse.pdf) ([bản Markdown](docs/reports/BAO_CAO_ReSkipFuse.md)) | Phương pháp, toàn bộ thực nghiệm, hướng đã loại bỏ, hạn chế |
| [Bảng điểm ReSkipFuse](results_v2/phase2/README.md) | Điểm từng ảnh, tên mô hình trong các tệp, cách kiểm tra lại |
| [Dữ liệu ngoài bộ Harvard](models/MMIF-CDDFuse/module_r/ngoai_harvard/README.md) | Nguồn, giấy phép, cách dựng |
| [Báo cáo đồ án](report_latex/main.pdf) | CDDFuse-AG |
| [Bài báo NCKH](paper_nckh/main.pdf) | CDDFuse-AG |
| [Slide bảo vệ đồ án](presentation_latex/CDDFuse_AG_Slide.pdf) | CDDFuse-AG |
| [Nhật ký thực nghiệm của đồ án](results_v2/PROGRESS.md) | Các lần huấn luyện của giai đoạn 1 |

---

## 7. Tác giả

- **Sinh viên:** Đỗ Trung Kiên, MSSV 20224869
- **Trường:** Đại học Bách khoa Hà Nội, Khoa học máy tính, Trường Công nghệ Thông tin và Truyền thông
- **Giảng viên hướng dẫn đồ án:** TS. Phạm Đăng Hải, PGS. TS. Phạm Văn Hải
- **Email:** kien.dt224869@sis.hust.edu.vn

---

## 8. Giấy phép và trích dẫn

Mã nguồn công khai phục vụ mục đích học thuật và nghiên cứu, không dùng cho mục đích thương mại. Mã nguồn CDDFuse trong kho thuộc về các tác giả của phương pháp này.

- **CDDFuse:** Zhao Z., Bai H., Zhang J. và cộng sự. *CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion.* CVPR 2023, tr. 5906–5916.
- **Ảnh Harvard:** The Whole Brain Atlas, Harvard Medical School; bản chia sẵn của [xianming-gu](https://github.com/xianming-gu/Havard-Medical-Image-Fusion-Datasets).
- **Dữ liệu ngoài:** [SynthRAD2023](https://zenodo.org/records/7260705) (CC BY-NC 4.0); OpenNeuro [ds003382](https://openneuro.org/datasets/ds003382), [ds002898](https://openneuro.org/datasets/ds002898), [ds004513](https://openneuro.org/datasets/ds004513) (CC0).
