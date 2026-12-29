# Bộ ảnh ngoài Harvard

Bộ thứ nhất, dùng để kiểm định ngoài CDDFuse gốc và ReSkipFuse (`refine-clean48`) trên người mà không mô hình nào từng thấy. Tiêu chí đánh giá được ghi lại trước khi có điểm; xem mục 5.4 của [báo cáo](../../../../docs/reports/BAO_CAO_ReSkipFuse.md). Bộ thứ hai, dùng để huấn luyện bổ sung (mục 5.5), được dựng bằng `build_set2.py` trên Kaggle.

| Loại ảnh | Nguồn | Người | Lát | Giấy phép |
|---|---|---|---|---|
| CT–MRI | SynthRAD2023, phần não, [Zenodo 7260705](https://zenodo.org/records/7260705) | 29 | 78 | CC BY-NC 4.0 |
| PET–MRI | Monash vis-fPET-fMRI, [ds003382](https://openneuro.org/datasets/ds003382) | 10 | 30 | CC0 |
| PET–MRI | Monash rsPET-MR, [ds002898](https://openneuro.org/datasets/ds002898) | 27 | 81 | CC0 |

Chưa tìm được bộ SPECT–MRI mở nào.

## Dựng lại bộ ảnh

Cần Python có `numpy`, `scipy`, `Pillow`. `SRC` là thư mục chứa ảnh gốc.

1. **CT:** `python get_synthrad.py SRC/synthrad 10 A`, rồi `B`, `C`. Mỗi bệnh viện lấy 10 người cách đều theo danh sách, chỉ tải phần cần (khoảng 20 MB mỗi người).
2. **PET ds003382:** với các người 02, 05, 06, 07, 08, 10, 12, 13, 14, 16, tải `*T1w.nii.gz` và `*rec-acstat*pet.nii.gz` thành `SRC/monash/sNN_T1.nii.gz` và `sNN_PET.nii.gz`.
3. **PET ds002898:** tải `sub-NN_T1w.nii.gz` thành `SRC/monash2/sNN_T1.nii.gz`. Ảnh PET gốc là chuỗi 356 khung, 1,5 GB mỗi người, nên chạy `pet_tinh_ds002898.py` trên Kaggle (CPU, khoảng 30 phút) để lấy trung bình 30 phút cuối, rồi chép `sub-NN_PET.nii.gz` về `SRC/monash2`.
4. **Căn PET vào MRI:** `python align_pet.py SRC SRC/align_pet.json m02 … n27` (`m` là ds003382, `n` là ds002898). Kết quả đã chạy có sẵn trong `align_pet.json`.
5. **Cắt lát:** `python build_set.py SRC data/ngoai_harvard palette.npy`.

## Quy tắc cắt

- Mỗi người 3 lát ngang, dưới đỉnh đầu 50, 70 và 90 mm; 256×256, mỗi điểm ảnh 1 mm.
- CT: cửa sổ não 0–80 HU, dày 5 mm. PET: dày 5 mm, tô theo thang 128 màu khôi phục từ ảnh Harvard (`palette.npy`).
- Bỏ lát bị khối xóa mặt cắt vào não: mép trước thẳng dài từ 70 điểm ảnh trở lên. Đã bỏ 12/90 lát CT, trong đó người 1BC037 mất cả ba lát. PET không bỏ lát nào.
- Người 24 của ds002898 có tệp ghi sai cỡ điểm ảnh (2,086 thay vì 1,391 mm), `nii.py` sửa lại khi đọc.

## Chấm điểm

```
python evaluate_module_r.py --runs RUNS --configs official refine-clean48 --folds 0 --split ngoai --data data/ngoai_harvard --extra --pretrained CDDFuse_MIF.pth --save_images IMG_f0 --out f0.csv
python outside_report.py CT f0.csv f1.csv f2.csv --cfg refine-clean48 --images IMG_f0 IMG_f1 IMG_f2 --data data/ngoai_harvard
```

## Khác ảnh Harvard ở chỗ nào

- MRI ở đây đều là T1. Cặp CT và SPECT của Harvard dùng T2; cặp PET của Harvard dùng T1.
- CT chụp để lập kế hoạch xạ trị. MRI của bệnh viện B có tiêm thuốc cản quang (tên chuỗi ghi `gd`). Bệnh viện C không ghi chuỗi, nhưng mạch máu sáng trên ảnh cho thấy cũng có tiêm, và nền não của họ tối nhất trong ba nơi.
- Người chụp PET đều khỏe mạnh. Hai bộ PET cùng một phòng thí nghiệm, nên chưa loại trừ được có người trùng nhau.

## Trích dẫn

- Thummerer A, van der Bijl E, Maspero M. SynthRAD2023 Grand Challenge dataset: synthetizing computed tomography for radiotherapy. Zenodo, 2023. doi:10.5281/zenodo.7260705
- Jamadar SD và cộng sự. Task-evoked simultaneous FDG-PET and fMRI data for measurement of neural metabolism in the human visual cortex. Scientific Data, 2021. Bộ ds003382.
- Jamadar SD và cộng sự. 'Monash rsPET-MR': Simultaneous BOLD-fMRI and constant infusion FDG-PET data of the resting human brain. Scientific Data 7, 363, 2020. doi:10.1038/s41597-020-00699-5. Bộ ds002898.
