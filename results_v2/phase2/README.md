# Bảng điểm của ReSkipFuse

Điểm của từng ảnh trong mọi thí nghiệm mà [báo cáo](../../docs/reports/BAO_CAO_ReSkipFuse.md) sử dụng. Số mục ghi trong bảng là số mục của báo cáo.

## Kiểm tra lại kết quả chính

```bash
# ReSkipFuse, mô hình dùng chung, trên tập kiểm thử
python models/MMIF-CDDFuse/module_r/final_report.py results_v2/phase2/module_r/test72_mo_mot_lan.csv --skip_ambiguous --cfg refine-clean48

# Cấu hình chuyên biệt
python models/MMIF-CDDFuse/module_r/final_report.py results_v2/phase2/module_r/test72_mo_mot_lan.csv --skip_ambiguous --cfg CT=refine-ct48 PET=refine-petmore48 SPECT=refine-clean48

# Số trường hợp mà từng phương pháp khác vượt CDDFuse
python results_v2/phase2/dem_truong_hop.py
```

`--skip_ambiguous` bỏ `21014.png` và `28011.png` ở CT và SPECT, vì hai tên này có ở cả hai cặp phương thức. Còn lại 68 ảnh, đúng như báo cáo. Không có tùy chọn này thì tính trên cả 72 ảnh.

## Tên mô hình trong các tệp

| Tên trong tệp | Mô hình |
|---|---|
| `official` | CDDFuse gốc, trọng số của tác giả |
| **`refine-clean48`** | **ReSkipFuse, mô hình dùng chung** |
| **`refine-ct48`** | ReSkipFuse chuyên biệt cho CT; dùng trong cấu hình chuyên biệt |
| **`refine-petmore48`** | ReSkipFuse chuyên biệt cho PET, có huấn luyện bổ sung dữ liệu ngoài; dùng trong cấu hình chuyên biệt |
| `refine-ctmore48`, `refine-pet48` | CT chuyên biệt có dữ liệu ngoài; PET chuyên biệt chỉ dùng Harvard |
| `refine-spectcdd48` | SPECT chuyên biệt, mức mục tiêu theo chỉ số; không đạt tiêu chí chấp nhận |
| `refine-spectm48` | SPECT thử nghiệm, mức mục tiêu thiên về SD và SCD; không dùng |
| `refine-chung48` | Dùng chung, mức mục tiêu theo chỉ số (đối chứng) |
| `refine-ctold48`, `refine-spectold48` | Chuyên biệt, mức mục tiêu đồng nhất (đối chứng) |
| `refine-clean48only`, `refine-clean48mean`, `refine-clean48cddfuse` | Đối chứng: đầu vào chỉ có ảnh CDDFuse; tối ưu trung bình; hàm mất mát của CDDFuse |
| `bal_sum_enc-clean` | Huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới, không có mô-đun tinh chỉnh |
| `refine-localf48` | ReSkipFuse trước khi có ràng buộc chống nhiễu bàn cờ |
| `refine-local48`, `refine-local48lo`, `refine-pix48`, `refine-unet48` | 4 lớp tích chập với hai tốc độ học; trường tiếp nhận 1×1; U-Net |
| `ba-bo-trong-so`, `ba` | Cấu hình chuyên biệt |

## Các cột

- `EN`, `VAR` (SD), `SF`, `MI_mutual` (MI), `SCD`, `VIF`, `QG` (Qabf), `SSIM`: tám chỉ số của bài báo CDDFuse, càng cao càng tốt.
- `NABF`: thành phần giả sinh ra khi hợp nhất, càng thấp càng tốt.
- `QM`, `FMI`, `QCB`, `QS`, `QC`, `QY`, `QSF`, `QNCIE`, `QTE`, `PSNR`, `QCV`, `CE`: 12 chỉ số độc lập, không dùng khi huấn luyện. `QCV` và `CE` càng thấp càng tốt.
- `SRC_share`: phần đóng góp của ảnh CT, PET hoặc SPECT vào ảnh hợp nhất (%). `BONE`: độ sáng của xương so với ảnh CT gốc (%). `MLI`: độ sáng trung bình.
- `fold` 0, 1, 2 là fold 1, 2, 3 trong báo cáo; `seed` 0, 1, 2 là lần chạy 1, 2, 3.
- `split`: `dev` là tập kiểm định, `test` là tập kiểm thử, `ngoai` là dữ liệu ngoài.

## Các tệp trong `module_r/`

| Tệp | Nội dung | Mục |
|---|---|---|
| `refine_clean48_dev.csv` | 9 lần chạy của mô hình dùng chung trên tập kiểm định | 5.1 |
| `test72_mo_mot_lan.csv` | Tập kiểm thử, đánh giá một lần, mọi mô hình | 5.2, 5.3 |
| `test136_ban_chung.csv`, `test136_bo_rieng.csv` | 136 ảnh của bài báo CDDFuse: mô hình dùng chung, cấu hình chuyên biệt | 5.2, 5.3 |
| `ba_bo_dev.csv`, `ablation_ba_nhom_dev.csv` | Mô hình chuyên biệt và các đối chứng trên tập kiểm định | 5.3, 7.2 |
| `ngoai_ct_*`, `ngoai_pet_*` | Kiểm định ngoài của mô hình dùng chung; `nen_den` là khi loại nền ngoài đầu | 5.4 |
| `niem_phong_*` | Kiểm định ngoài sau khi huấn luyện bổ sung dữ liệu ngoài | 5.5 |
| `vet_caro_lua_thuoc_do.py`, `.txt` | Vì sao nhiễu bàn cờ không bị chỉ số phát hiện | 6 |
| `refine_clean48_doi_chung.csv`, `train_lai_ca_cddfuse_dev.csv` | Nghiên cứu loại bỏ thành phần | 7.1 |
| `refine_startf_dev.csv` | Phiên bản chưa có ràng buộc chống nhiễu bàn cờ | 6, 8 |
| `refine_cong_co_dinh*.py`, `.txt` | Cộng ảnh nguồn với hệ số cố định | 3 |
| `refine_dotA_dev.csv` | Trường tiếp nhận 1×1, 4 lớp tích chập, U-Net | 3, 8 |
| `pilot_kaggle_dev.csv` | Tinh chỉnh CDDFuse với 10 cấu hình hàm mất mát | 8 |
| `refine_kaggle_dot1.txt`, `refine_dot1_*`, `refine_dot2_dev.csv`, `refine_p48_*` | Các cấu hình U-Net và chẩn đoán vì sao huấn luyện không ổn định | 8 |
| `loss_cua_CDDFuse_tren_train.txt` | Hàm mất mát của CDDFuse trên các ảnh đơn giản | 2 |
| `bai_bao_goc_chay_lai.csv`, `bai_bao_goc_trung_ca.csv` | Chạy lại CDDFuse trên 136 ảnh của bài báo; ảnh nào trùng bệnh nhân với tập huấn luyện | 2, 5.2 |
| `checkpoint_cu_cham_lai.csv`, `checkpoint_cu_thong_tin.tsv` | Đánh giá lại các mô hình của giai đoạn trước theo đúng quy trình | 2, 9 |
| `mo_hinh_moi_68_anh_test.csv`, `mo_hinh_moi_136_anh_bai_bao.csv` | FILM, EMMA, ReFusion, GIFNet, MATR. `EMMAswap` là EMMA khi đổi chỗ hai ảnh đầu vào | 9 |
| `test72_do_sang.csv` | Tỷ lệ điểm ảnh sáng hơn cả hai ảnh nguồn | 10 |

## Các tệp khác

| Tệp | Nội dung |
|---|---|
| `mo_hinh_khac_68_anh.csv` | 16 phương pháp đã công bố, trên đúng các ảnh mà CDDFuse được đánh giá |
| `all_models_rerun.csv`, `zscore_8metric.csv` | Điểm trung bình của mọi phương pháp, dùng để xếp hạng z trong `final_report.py`. Các dòng `cua_ta` và `bien_the_noi_bo` được đánh giá **trước khi** sửa quy trình (mục 2), nên thấp hơn điểm thật; điểm đúng nằm ở `module_r/checkpoint_cu_cham_lai.csv` |
| `residual_check_2026-12-24/` | Kiểm tra dẫn tới việc sửa quy trình đánh giá |
| `mmif_inet/`, `dspfusion/` | Chạy MMIF-INet và DSPFusion từ mã nguồn công khai. Cột có đuôi `_g` là khi ghép lại màu của ảnh nguồn; `cham_nen_den.csv` là khi đưa nền của ảnh DSPFusion về màu đen |

Trọng số và ảnh hợp nhất không kèm trong kho.
