# ReSkipFuse: cải tiến CDDFuse cho bài toán hợp nhất ảnh y tế đa phương thức

*Báo cáo nghiên cứu, ngày 29/12/2026. Toàn bộ thí nghiệm đã hoàn thành; tập kiểm thử chỉ được đánh giá một lần.*

## 1. Tóm tắt

- **Vấn đề:** bộ giải mã của CDDFuse có sẵn kết nối tắt cộng ảnh nguồn vào đầu ra, nhưng tác giả tắt kết nối này đối với ảnh y tế. Thông tin bị mất ở các tầng trước vì thế không được khôi phục.
- **Phương pháp đề xuất:** ReSkipFuse, viết tắt của Restored-Skip Fusion (hợp nhất với kết nối tắt được khôi phục). Phương pháp này khôi phục kết nối tắt và thay hệ số cố định bằng một mô-đun tinh chỉnh gồm 4 lớp tích chập, dự đoán phần dư cho từng điểm ảnh. Mô-đun có 64 nghìn tham số, bằng 5% CDDFuse; trọng số của CDDFuse được giữ cố định. Hàm mục tiêu mới luôn ưu tiên chỉ số đang cải thiện ít nhất so với CDDFuse.
- **Kiểm định chéo theo bệnh nhân:** cả 9 lần chạy đều vượt CDDFuse ở 24/24 trường hợp (8 chỉ số × 3 cặp phương thức).
- **Tập kiểm thử, đánh giá một lần:** vượt CDDFuse ở 24/24 trường hợp.
- **Mức cải thiện không đồng đều:** rõ ở MI, SCD, VIF; vừa phải ở SD, SF, Qabf; dưới 1% ở EN và SSIM, vì hai chỉ số này đã gần cận trên.
- **Cấu hình chuyên biệt cho CT và PET (SPECT dùng mô hình dùng chung):** vượt CDDFuse ở 23/24 trường hợp trên tập kiểm thử, thấp hơn ở SSIM của CT (−0,2%). Mức cải thiện trung bình 8 chỉ số là +4,9% ở CT, +2,6% ở PET, +6,6% ở SPECT; mô hình dùng chung đạt +3,4%, +2,4% và +6,6%.
- **Nghiên cứu loại bỏ thành phần:** cộng ảnh nguồn với hệ số cố định chỉ đạt tối đa 15/24 trường hợp; dùng hàm mất mát gốc của CDDFuse chỉ đạt 10/24. Huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới, không thêm mô-đun, đạt 22/24. **Phần lớn mức cải thiện đến từ hàm mục tiêu mới**; mô-đun tinh chỉnh giúp đạt mức đó với chi phí huấn luyện thấp hơn.
- **Kiểm soát việc tối ưu theo chỉ số:** phiên bản đầu tiên tạo nhiễu bàn cờ làm tăng SF một cách giả tạo. Lỗi đã được phát hiện, ràng buộc trong hàm mục tiêu và mô hình được huấn luyện lại từ đầu (mục 6).
- **Giới hạn của kết luận:** chưa có đánh giá lâm sàng. Mô hình được tối ưu trực tiếp trên các chỉ số dùng để đánh giá, nên kết quả cần đọc kèm 12 chỉ số độc lập (vượt CDDFuse ở 25/36 trường hợp).

### 1.1. Thuật ngữ sử dụng trong báo cáo

**Bảng 1. Thuật ngữ và cách hiểu**

| Thuật ngữ | Tiếng Anh | Nghĩa trong báo cáo |
|---|---|---|
| Mô hình cơ sở | baseline | CDDFuse gốc với trọng số do tác giả công bố; mốc để so sánh |
| **ReSkipFuse** | proposed method | Tên của mô hình đề xuất: CDDFuse giữ cố định, cộng thêm mô-đun tinh chỉnh |
| Mô-đun tinh chỉnh | refinement module | 4 lớp tích chập đặt sau CDDFuse, là phần duy nhất được huấn luyện |
| Phần dư U | residual | Giá trị mô-đun cộng thêm vào từng điểm ảnh của CDDFuse |
| Kết nối tắt | skip connection | Đường đưa thẳng ảnh nguồn tới cuối mạng |
| Cặp phương thức | modality pair | MRI ghép với CT, PET hoặc SPECT; gọi tắt là CT, PET, SPECT |
| **Mô hình dùng chung** | unified model | Một bộ trọng số ReSkipFuse xử lý cả ba cặp phương thức |
| **Mô hình chuyên biệt** | modality-specific model | Bộ trọng số ReSkipFuse chỉ huấn luyện cho một cặp phương thức |
| Cấu hình chuyên biệt | – | Cách dùng mô hình được chọn ở mục 5.3: CT và PET dùng mô hình chuyên biệt, SPECT dùng mô hình dùng chung |
| Mức mục tiêu đồng nhất | uniform target | Mọi chỉ số được yêu cầu tăng cùng một tỷ lệ |
| Mức mục tiêu theo chỉ số | metric-specific target | Mỗi chỉ số có một mức cần đạt riêng |
| **Dữ liệu ngoài** | external dataset | Bộ dữ liệu công khai khác, không thuộc bộ Harvard |
| **Huấn luyện bổ sung dữ liệu ngoài** | training-set extension | Đưa thêm bệnh nhân từ dữ liệu ngoài vào tập huấn luyện |
| **Kiểm định ngoài** | external validation | Đánh giá trên bệnh nhân của dữ liệu ngoài |
| Khả năng tổng quát hóa | generalization | Mức độ giữ được kết quả trên bệnh nhân hoặc cơ sở chưa gặp |
| Kiểm định chéo 3 phần | 3-fold cross-validation | Chia bệnh nhân thành 3 phần (fold); huấn luyện trên hai phần, kiểm định trên phần còn lại |
| Tập kiểm định, tập kiểm thử | validation set, test set | Tập dùng để chọn thiết kế; tập chỉ dùng một lần để báo cáo |
| Hạt giống ngẫu nhiên | random seed | Số quyết định giá trị khởi tạo; đổi hạt giống để kiểm tra tính lặp lại |
| Nghiên cứu loại bỏ thành phần | ablation study | Bỏ hoặc thay một thành phần, giữ nguyên các thành phần khác, để đo tác dụng của nó |
| Cận trên thực nghiệm | empirical upper bound | Mức cải thiện lớn nhất khi tối ưu trực tiếp từng điểm ảnh, không qua mạng |
| Tỷ lệ cận trên | – | Mức cải thiện đạt được chia cho cận trên thực nghiệm |
| Nhiễu bàn cờ | checkerboard artifact | Các điểm sáng tối xen kẽ không có trong ảnh nguồn |
| Tiêu chí xác định trước | pre-specified criteria | Điều kiện đạt hoặc không đạt được ghi lại trước khi chạy thí nghiệm |

**Cách đếm kết quả.** Một *trường hợp* là một chỉ số trên một cặp phương thức. Với 8 chỉ số và 3 cặp phương thức có 24 trường hợp. "Vượt CDDFuse ở 24/24 trường hợp" nghĩa là điểm trung bình cao hơn CDDFuse ở mọi chỉ số của mọi cặp.

**Bảng 2. Tám chỉ số đánh giá của bài báo CDDFuse (đều càng cao càng tốt)**

| Chỉ số | Tên đầy đủ | Đo điều gì |
|---|---|---|
| EN | Entropy | Lượng thông tin trong ảnh hợp nhất |
| SD | Độ lệch chuẩn (standard deviation) | Độ tương phản |
| SF | Tần số không gian (spatial frequency) | Độ sắc nét, qua chênh lệch giữa các điểm kề nhau |
| MI | Thông tin tương hỗ (mutual information) | Thông tin chung giữa ảnh hợp nhất và hai ảnh nguồn |
| SCD | Tổng tương quan của hiệu (sum of the correlations of differences) | Phần riêng của từng ảnh nguồn còn giữ được |
| VIF | Độ trung thực thông tin thị giác (visual information fidelity) | Thông tin giữ được theo mô hình thị giác người |
| Qabf | Chất lượng truyền cạnh (edge-based quality) | Mức giữ cạnh từ ảnh nguồn |
| SSIM | Độ tương đồng cấu trúc (structural similarity) | Độ giống về cấu trúc với ảnh nguồn |

Báo cáo còn dùng NABF, chỉ số đo thành phần giả (artifact) sinh ra khi hợp nhất, càng thấp càng tốt. NABF không nằm trong 24 trường hợp.

## 2. Đặt vấn đề

Rà soát các thí nghiệm của giai đoạn trước cho thấy ba vấn đề:

1. **Quy trình huấn luyện và đánh giá không nhất quán.** Khi huấn luyện, bộ giải mã được cộng thêm ảnh CT/PET/SPECT; khi đánh giá, phép cộng này bị bỏ. Sau khi sửa, mô hình cuối của giai đoạn trước (AsymD-Comb-WAvg-SML) tăng điểm tổng hợp z từ +0,17 lên +0,74, so với +0,65 của CDDFuse (z càng cao càng tốt).
2. **Rò rỉ dữ liệu ở mức bệnh nhân (data leakage).** Mọi bệnh nhân trong tập kiểm thử đều có lát cắt khác nằm trong tập huấn luyện. Các thí nghiệm mới vì vậy chia dữ liệu theo bệnh nhân thành 3 fold.
3. **Hàm mất mát của CDDFuse không khuyến khích giữ thông tin PET và SPECT.** Trên tập huấn luyện, sao chép nguyên ảnh MRI cho giá trị mất mát thấp hơn ảnh hợp nhất của CDDFuse ở 99% số lát SPECT (trung bình 0,21 so với 0,33) và 100% số lát PET (0,46 so với 0,63). Huấn luyện lâu hơn với hàm này vì thế không khắc phục được vấn đề.

Mô hình cơ sở được tái lập chính xác: chạy lại CDDFuse trên 136 ảnh của bài báo cho kết quả khớp cả 24 số trong Bảng 5 của bài.

## 3. Cơ sở của phương pháp đề xuất

Thiết kế xuất phát từ phân tích chính CDDFuse. Mỗi bước dưới đây khắc phục một hạn chế đo được ở bước trước.

**Bước 1. Xác định dư địa cải thiện.** Trên 735 lát cắt huấn luyện, ảnh hợp nhất được tối ưu trực tiếp ở từng điểm ảnh để nâng chỉ số cải thiện ít nhất. Cả 8 chỉ số cùng tăng ở cả ba cặp phương thức (Bảng 3). Kết quả này là cận trên thực nghiệm; nhiệm vụ còn lại là huấn luyện một mạng đạt gần mức đó trên bệnh nhân mới.

**Bảng 3. Cận trên thực nghiệm của mức cải thiện, tính theo % điểm của CDDFuse**

| | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---|---|---|---|---|---|---|---|
| CT | +1,5% | +3,1% | +3,9% | +6,6% | +8,0% | +5,1% | +3,1% | +1,3% |
| PET | +0,6% | +1,9% | +2,8% | +3,9% | +6,7% | +2,7% | +2,3% | +0,6% |
| SPECT | +1,9% | +4,5% | +3,3% | +0,9% | +40,9% | +2,2% | +1,9% | +1,0% |

**Bước 2. Xác định vị trí mất thông tin.** Vị trí này nằm ở tầng cuối của bộ giải mã. Trong mã nguồn của tác giả:

- Ảnh hồng ngoại và ảnh khả kiến: ảnh hợp nhất = sigmoid(đầu ra **+ ảnh nguồn**).
- Ảnh y tế: ảnh hợp nhất = sigmoid(đầu ra). Kết nối tắt từ ảnh nguồn bị tắt.

Ảnh y tế vì thế chỉ được tái tạo từ đặc trưng đã hợp nhất, nên thông tin mất ở các tầng trước không lấy lại được. Ví dụ, xương trên ảnh CT có độ sáng trung bình 252 (thang 0–255), nhưng trong ảnh của CDDFuse chỉ còn 224 và không đồng đều (Hình 7).

**Bước 3. Khôi phục kết nối tắt với hệ số cố định.** Cách này chưa đủ. Trong 80 cấu hình đã thử, mỗi cấu hình dùng một hệ số cố định cho MRI và một hệ số cho ảnh nguồn còn lại, cấu hình tốt nhất vượt CDDFuse ở 15/24 trường hợp; chọn riêng hệ số cho từng cặp phương thức cũng chỉ đạt 16/24. Hệ số càng lớn thì SD và SCD càng tăng, nhưng MI, VIF và Qabf giảm. Nguyên nhân là có vùng cần tăng và có vùng cần giảm, nên một hệ số chung cho cả ảnh luôn phải đánh đổi.

**Bước 4. Dự đoán phần dư cho từng điểm ảnh.** SF, Qabf và SSIM đo cạnh và cấu trúc chứ không đo từng điểm rời rạc. Mỗi điểm ảnh vì vậy cần thông tin từ vùng lân cận, tức là cần trường tiếp nhận (receptive field) đủ rộng.

**Bảng 4. So sánh các cách đưa ảnh nguồn vào đầu ra của CDDFuse**

| Cách đưa ảnh nguồn vào | Tham số thêm | Vượt CDDFuse (/24) | Tỷ lệ cận trên |
|---|---|---:|---|
| Hệ số cố định, tốt nhất trong 80 cấu hình | 0 | 15 | 3% |
| Phần dư theo điểm ảnh, trường tiếp nhận 1×1 | 7 nghìn | 20 | 32% |
| **Phần dư theo điểm ảnh, trường tiếp nhận 9×9 (ReSkipFuse)** | **64 nghìn** | **24** | **73%** |
| Phần dư theo điểm ảnh, U-Net lớn gấp 17 lần | 1,10 triệu | 24 | 80% |

Số liệu đo trên 72 lát cắt kiểm định của fold 1. *Tỷ lệ cận trên* là mức cải thiện đạt được chia cho cận trên thực nghiệm, lấy trung bình 24 trường hợp. Cận trên của cột này được ước lượng từ 36 lát cắt, có trước Bảng 3; tính theo Bảng 3 thì thứ tự và kết luận không đổi. Các mô hình trong bảng được huấn luyện trước khi có ràng buộc chống nhiễu bàn cờ (mục 6), nên bảng chỉ dùng để so sánh nội bộ.

U-Net cao hơn 7 điểm phần trăm, dưới ngưỡng 10 đã xác định trước, và huấn luyện kém ổn định (mục 8). Vì vậy cấu hình 4 lớp tích chập được chọn.

**Bước 5. Thiết kế hàm mục tiêu.** Hàm mất mát của CDDFuse không hướng tới 8 chỉ số đánh giá, và với PET, SPECT còn khuyến khích bỏ thông tin (mục 2). Hàm mục tiêu mới ở mỗi bước ưu tiên **chỉ số đang cải thiện ít nhất so với CDDFuse**, nên mạng không có lợi khi tăng chỉ số này bằng cách giảm chỉ số khác. Khi huấn luyện tiếp CDDFuse mà không thêm mô-đun, 10 cấu hình hàm mất mát khác đạt 9–17/24 trường hợp, còn hàm mục tiêu này đạt 22/24 (mục 8). Như vậy phần lớn mức cải thiện đến từ hàm mục tiêu. Mô-đun tinh chỉnh giúp đạt mức đó khi chỉ huấn luyện 5% số tham số, nhanh hơn khoảng 5 lần, giữ nguyên CDDFuse và không làm giảm EN ở PET và SPECT như khi huấn luyện lại toàn bộ.

**Công trình liên quan.** FusionBooster (arXiv 2305.05970, 2023) cũng đặt thêm một mạng sau mô hình hợp nhất có sẵn để khôi phục thông tin bị thiếu. ReSkipFuse khác ở hai điểm: tận dụng đúng kết nối tắt có sẵn trong CDDFuse, và dùng hàm mục tiêu ưu tiên chỉ số cải thiện ít nhất.

## 4. Phương pháp đề xuất: ReSkipFuse

![Kiến trúc của ReSkipFuse](../figures/refine_kien_truc.svg)

*Hình 1. Kiến trúc của ReSkipFuse. Màu xanh: mô-đun tinh chỉnh, được huấn luyện. Màu xám: CDDFuse, giữ cố định.*

- **Mô hình:** F = σ(σ⁻¹(F₀) + U). Trong đó F là ảnh hợp nhất cuối cùng, σ là hàm sigmoid, F₀ là ảnh của CDDFuse sau khi chuẩn hóa min–max về 0–255 như lúc đánh giá, U là phần dư. U được dự đoán bởi 4 lớp tích chập 3×3 từ ba ảnh vào: MRI, ảnh nguồn còn lại (CT, PET hoặc SPECT) và F₀.
- **Khởi tạo bằng 0 (zero initialization):** ban đầu U bằng 0 ở mọi điểm nên F trùng với F₀. Mô-đun chỉ học phần chênh lệch so với CDDFuse.
- **Hàm mục tiêu:** với chỉ số thứ k, mức cải thiện tương đối là gₖ = mₖ(F) / mₖ(F₀) − 1. Hàm mất mát L = T · ln Σₖ exp(−gₖ / T) dồn trọng số vào chỉ số có gₖ nhỏ nhất. Nhiệt độ T giảm dần từ 0,15 xuống 0,01: ban đầu các chỉ số được chú ý gần như nhau, về sau tập trung vào chỉ số thấp nhất.
- **Hai ràng buộc chất lượng ảnh:** NABF và cường độ nhiễu bàn cờ (mục 6) được đưa vào hàm mục tiêu với hệ số 0,1 để không xấu hơn CDDFuse.
- **Số hạng phạt bão hòa (saturation penalty):** khi phần dư lớn tới mức điểm ảnh thành đen hoặc trắng hoàn toàn, một số hạng phạt nhỏ kéo nó trở lại. Trong điều kiện huấn luyện bình thường, số hạng này gần bằng 0.
- **Thiết lập huấn luyện:** 20.000 bước, mỗi lô (batch) 6 lát cắt (2 CT, 2 PET, 2 SPECT), số thực 32 bit, GPU T4 của Kaggle.
- **Chi phí suy luận (inference):** một ảnh 256×256 mất 187 ms so với 184 ms của CDDFuse trên laptop RTX 3050, tức là chậm hơn khoảng 2%.

### 4.1. Ví dụ tính cho một điểm ảnh

![Tính giá trị đầu ra của một điểm ảnh](../figures/tinh_mot_diem.png)

*Hình 2. Số liệu thật từ một lát CT của tập kiểm định (fold 1, lần chạy 1). Điểm ảnh được chọn trên xương để minh họa rõ tác dụng, không đại diện cho toàn ảnh.*

Hàm σ⁻¹ đưa độ sáng từ khoảng 0–1 ra thang không giới hạn để có thể cộng phần dư bất kỳ. Hàm σ đưa kết quả trở lại, nên giá trị luôn nằm trong khoảng 0–1.

### 4.2. Phép tích chập và trường tiếp nhận

![Phép tích chập và trường tiếp nhận](../figures/tinh_tich_chap.png)

*Hình 3. Mỗi lớp nhân 9 điểm lân cận với 9 hệ số rồi cộng lại. Bốn lớp nối tiếp cho trường tiếp nhận 9×9, tức là mỗi điểm ra phụ thuộc vào vùng 9×9 quanh nó.*

### 4.3. Phân bố trọng số của hàm mục tiêu

![Trọng số của hàm mục tiêu cho từng chỉ số](../figures/tinh_muc_tieu.png)

*Hình 4. Tính trên cùng lát CT với Hình 2, ở giai đoạn cuối của quá trình huấn luyện. NABF và nhiễu bàn cờ là hai ràng buộc chất lượng ảnh, đã nhân hệ số 0,1.*

Nếu hàm mục tiêu là trung bình các chỉ số như cách thông thường, mạng sẽ tăng chỉ số dễ tăng và bỏ qua chỉ số khó. Thí nghiệm ở Bảng 15 xác nhận điều này: ở CT, MI tăng 34,8% và VIF tăng 49,6%, nhưng EN giảm 8,5% và SF giảm 4,5%; tổng cộng chỉ vượt CDDFuse ở 14/24 trường hợp. Hình 4 cũng cho thấy EN khó tăng: riêng lát này vẫn thấp hơn CDDFuse 0,1%, dù trung bình của fold thì cao hơn.

## 5. Kết quả thực nghiệm

### 5.1. Kiểm định chéo theo bệnh nhân

Bệnh nhân được chia thành 3 fold. Mỗi lần chạy giữ lại một fold làm tập kiểm định gồm 72 lát cắt. Mỗi fold được huấn luyện 3 lần với 3 hạt giống ngẫu nhiên khác nhau, tổng cộng 9 lần chạy. Kết quả của cả 9 lần đều được báo cáo.

![Kiểm định chéo 3 phần theo bệnh nhân](../figures/tinh_chia_nhom.png)

*Hình 5. Kiểm định chéo 3 phần theo bệnh nhân (patient-wise 3-fold cross-validation).*

**Bảng 5. Kết quả của 9 lần chạy trên tập kiểm định**

| Fold | Lần chạy | Trường hợp vượt | Mức cải thiện thấp nhất | Tỷ lệ cận trên | 12 chỉ số độc lập | Ca vượt cả 8 chỉ số |
|---|---|---|---|---|---|---|
| 1 | 1 | 24/24 | +0,2% (SSIM của PET) | 69% | 25/36 | 7/8 |
| 1 | 2 | 24/24 | +0,2% (SSIM của PET) | 69% | 26/36 | 7/8 |
| 1 | 3 | 24/24 | +0,2% (EN của SPECT) | 68% | 25/36 | 7/8 |
| 2 | 1 | 24/24 | +0,1% (SSIM của SPECT) | 60% | 21/36 | 10/11 |
| 2 | 2 | 24/24 | +0,1% (SSIM của SPECT) | 61% | 21/36 | 10/11 |
| 2 | 3 | 24/24 | +0,1% (SSIM của SPECT) | 61% | 22/36 | 9/11 |
| 3 | 1 | 24/24 | +0,2% (SSIM của PET) | 66% | 25/36 | 8/9 |
| 3 | 2 | 24/24 | +0,2% (SSIM của PET) | 65% | 25/36 | 7/9 |
| 3 | 3 | 24/24 | +0,1% (EN của SPECT) | 62% | 22/36 | 8/9 |

![Mức cải thiện so với CDDFuse của từng lần chạy](../figures/refine_cac_lan_train.svg)

*Hình 6. Mức cải thiện so với CDDFuse theo từng chỉ số. Mỗi chấm là một lần chạy, mỗi hàng nhỏ là một fold. Bên phải vạch 0 là tốt hơn CDDFuse. Thang đo của ba cặp phương thức khác nhau.*

**Bảng 6. Điểm trên tập kiểm định của fold 1, lần chạy 1: CDDFuse → ReSkipFuse (mức thay đổi)**

| Chỉ số | CT | PET | SPECT |
|---|---|---|---|
| EN | 4,12 → 4,14 (+0,5%) | 5,46 → 5,49 (+0,5%) | 5,10 → 5,11 (+0,3%) |
| SD | 81,63 → 83,29 (+2,0%) | 87,47 → 88,57 (+1,3%) | 56,55 → 57,76 (+2,1%) |
| SF | 31,78 → 32,77 (+3,1%) | 40,52 → 41,21 (+1,7%) | 17,73 → 17,97 (+1,4%) |
| MI | 1,932 → 2,040 (+5,6%) | 2,402 → 2,560 (+6,6%) | 2,904 → 2,990 (+3,0%) |
| SCD | 1,304 → 1,362 (+4,4%) | 1,534 → 1,622 (+5,7%) | 1,120 → 1,373 (+22,5%) |
| VIF | 0,557 → 0,602 (+8,1%) | 0,741 → 0,780 (+5,3%) | 0,899 → 0,938 (+4,4%) |
| Qabf | 0,616 → 0,636 (+3,3%) | 0,765 → 0,780 (+1,9%) | 0,738 → 0,752 (+2,0%) |
| SSIM | 1,546 → 1,557 (+0,7%) | 1,424 → 1,427 (+0,2%) | 1,416 → 1,426 (+0,7%) |
| NABF (càng thấp càng tốt) | 0,018 → 0,011 (−40,1%) | 0,008 → 0,004 (−48,8%) | 0,034 → 0,030 (−10,0%) |

SCD của SPECT tăng nhiều một phần vì giá trị ban đầu thấp.

**Phân tích phần thay đổi.** Ở CT, mô-đun làm sáng vùng xương: độ sáng trung bình tăng từ 224 lên 230 (ảnh CT gốc là 252), độ lệch chuẩn trong vùng xương giảm từ 28 xuống 20, tức là xương đồng đều hơn (Hình 7). Ở PET, vùng có mức xám 50–200 sáng thêm 7 đến 11 mức, nhưng vùng màu vàng (mức xám trên 200) tối đi khoảng 2 mức. Ở SPECT, vùng có tín hiệu sáng thêm 3 đến 4 mức, vùng không có tín hiệu khoảng 2 mức. Mức điều chỉnh trung bình nhỏ: 6,9 mức xám ở CT, 4,6 ở PET và 3,5 ở SPECT (thang 0–255). Vì vậy khác biệt ở PET và SPECT hầu như không nhận ra bằng mắt thường.

![Phần thay đổi của ReSkipFuse ở từng điểm ảnh](../figures/refine_luong_cong.png)

*Hình 7. Mỗi cặp phương thức lấy lát cắt có mức cải thiện trung vị trong fold 1, không chọn lát đẹp nhất. Cột phải: đỏ là vùng được làm sáng thêm, xanh là vùng bị làm tối đi.*

### 5.2. Kết quả trên tập kiểm thử

Tập kiểm thử gồm 68 ảnh: 22 CT, 24 PET và 22 SPECT. Mỗi ảnh được đánh giá bằng mô hình không huấn luyện trên bệnh nhân đó. Tập này chỉ được dùng một lần, sau khi đã chốt thiết kế.

**Bảng 7. Kết quả trên tập kiểm thử: CDDFuse → ReSkipFuse (mức thay đổi)**

| Chỉ số | CT | PET | SPECT |
|---|---|---|---|
| EN | 4,71 → 4,74 (+0,7%) | 5,63 → 5,66 (+0,4%) | 5,13 → 5,15 (+0,4%) |
| SD | 80,93 → 83,11 (+2,7%) | 87,81 → 89,13 (+1,5%) | 59,72 → 61,20 (+2,5%) |
| SF | 36,87 → 37,51 (+1,7%) | 34,58 → 35,30 (+2,1%) | 22,10 → 22,45 (+1,6%) |
| MI | 2,133 → 2,265 (+6,2%) | 2,539 → 2,625 (+3,4%) | 3,070 → 3,157 (+2,8%) |
| SCD | 1,464 → 1,513 (+3,4%) | 1,477 → 1,567 (+6,1%) | 0,957 → 1,351 (+41,1%) |
| VIF | 0,516 → 0,563 (+9,0%) | 0,749 → 0,770 (+2,9%) | 0,902 → 0,929 (+3,0%) |
| Qabf | 0,609 → 0,631 (+3,5%) | 0,723 → 0,740 (+2,3%) | 0,755 → 0,760 (+0,7%) |
| SSIM | 1,473 → 1,476 (+0,2%) | 1,411 → 1,415 (+0,2%) | 1,421 → 1,428 (+0,5%) |
| NABF (càng thấp càng tốt) | 0,020 → 0,014 (−29,1%) | 0,009 → 0,004 (−52,7%) | 0,023 → 0,021 (−9,8%) |

- **Số trường hợp vượt CDDFuse:** 24/24.
- **Kiểm định thống kê theo ca:** trên 24 ca, 8/8 chỉ số cao hơn CDDFuse có ý nghĩa thống kê (kiểm định Wilcoxon, p < 0,05).
- **Tiêu chí xác định trước:** mỗi cặp phương thức vượt CDDFuse ở ít nhất 6/8 chỉ số, có ý nghĩa thống kê khi gộp theo ca; EN và SSIM không giảm quá 1%. Kết quả: **đạt**.
- **12 chỉ số độc lập (không dùng khi huấn luyện):** cao hơn ở 22/36 trường hợp.
- **Trên 136 ảnh của bài báo CDDFuse** (đánh giá theo đúng mã nguồn của tác giả): cao hơn ở 24/24 trường hợp.

### 5.3. Mô hình chuyên biệt theo cặp phương thức

Khi sử dụng, cặp phương thức luôn biết trước vì mỗi loại ảnh đến từ một thiết bị khác nhau. Do đó có thể huấn luyện một mô hình chuyên biệt cho mỗi cặp. Kiến trúc và CDDFuse giữ nguyên; mỗi mô hình vẫn có 64 nghìn tham số. So với mô hình dùng chung, cách huấn luyện có ba thay đổi, mỗi thay đổi khắc phục một hạn chế đo được:

1. **Tách trọng số theo cặp phương thức.** Dư địa cải thiện của ba cặp khác nhau (Bảng 3), nên mô hình dùng chung phải dung hòa cả ba.
2. **Đặt mức mục tiêu theo chỉ số.** Mô hình dùng chung yêu cầu 8 chỉ số tăng cùng một tỷ lệ. EN và SSIM chỉ còn tăng được 1–2% nên kìm hãm sáu chỉ số còn lại. Mô hình chuyên biệt chỉ yêu cầu EN và SSIM không thấp hơn CDDFuse; sáu chỉ số kia lấy mức mục tiêu theo mô hình tốt nhất trong kho mã nguồn ở chỉ số đó, nếu cận trên thực nghiệm cho thấy có thể đạt được.
3. **Tối ưu điểm trung bình, kèm ràng buộc trên từng lát cắt.** Kết quả được báo cáo bằng điểm trung bình của cả tập ảnh, nên hàm mục tiêu cũng hướng tới điểm trung bình. Để lát dễ không bù cho lát khó, mỗi lát thấp hơn CDDFuse ở chỉ số nào thì bị phạt đúng phần thấp hơn đó.

Mô hình CT dùng cả ba thay đổi. Mô hình PET chỉ dùng thay đổi thứ nhất, vì ở các thí nghiệm thăm dò hai thay đổi sau làm SSIM của PET thấp hơn CDDFuse; mô hình này được huấn luyện bổ sung dữ liệu ngoài (mục 5.5). Mô hình chuyên biệt cho SPECT không đạt tiêu chí chấp nhận: EN thấp hơn CDDFuse 0,2% trên tập kiểm định. SPECT vì vậy dùng mô hình dùng chung. Tổ hợp ba lựa chọn này được gọi là **cấu hình chuyên biệt**.

**Bảng 8. Tập kiểm định, 216 lát cắt của ba fold: điểm (mức thay đổi so với CDDFuse)**

| | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---|---|---|---|---|---|---|---|
| CT, CDDFuse | 4,180 | 84,69 | 33,99 | 1,880 | 1,315 | 0,532 | 0,616 | 1,522 |
| CT, dùng chung | 4,200 (+0,5%) | 86,71 (+2,4%) | 34,88 (+2,6%) | 1,994 (+6,1%) | 1,380 (+5,0%) | 0,576 (+8,1%) | 0,634 (+3,0%) | 1,532 (+0,6%) |
| **CT, chuyên biệt** | **4,190** (+0,2%) | **89,05** (+5,2%) | **34,97** (+2,9%) | **1,991** (+5,9%) | **1,474** (+12,1%) | **0,577** (+8,5%) | **0,643** (+4,5%) | **1,527** (+0,3%) |
| PET, CDDFuse | 5,459 | 86,22 | 34,99 | 2,497 | 1,536 | 0,784 | 0,756 | 1,422 |
| PET, dùng chung | 5,487 (+0,5%) | 87,40 (+1,4%) | 35,74 (+2,2%) | 2,595 (+3,9%) | 1,618 (+5,3%) | 0,808 (+3,1%) | 0,770 (+1,9%) | 1,425 (+0,2%) |
| **PET, chuyên biệt** | **5,484** (+0,5%) | **87,78** (+1,8%) | **35,83** (+2,4%) | **2,599** (+4,1%) | **1,638** (+6,6%) | **0,806** (+2,8%) | **0,770** (+1,9%) | **1,426** (+0,3%) |
| SPECT, CDDFuse | 4,668 | 56,64 | 19,36 | 2,761 | 1,082 | 0,903 | 0,757 | 1,479 |
| **SPECT, dùng chung (được chọn)** | 4,685 (+0,4%) | 57,91 (+2,2%) | 19,65 (+1,5%) | 2,850 (+3,2%) | 1,337 (+23,6%) | 0,935 (+3,6%) | 0,766 (+1,2%) | 1,484 (+0,4%) |

**Bảng 9. Tập kiểm thử, 68 ảnh, đánh giá một lần: điểm (mức thay đổi so với CDDFuse)**

| | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---|---|---|---|---|---|---|---|
| CT, CDDFuse | 4,711 | 80,93 | 36,87 | 2,133 | 1,464 | 0,516 | 0,609 | 1,473 |
| CT, dùng chung | 4,744 (+0,7%) | 83,11 (+2,7%) | 37,51 (+1,7%) | 2,265 (+6,2%) | 1,513 (+3,4%) | 0,563 (+9,0%) | 0,631 (+3,5%) | 1,476 (+0,2%) |
| **CT, chuyên biệt** | **4,746** (+0,7%) | **85,99** (+6,3%) | **37,98** (+3,0%) | **2,261** (+6,0%) | **1,589** (+8,6%) | **0,566** (+9,7%) | **0,639** (+4,8%) | **1,470** (−0,2%) |
| PET, CDDFuse | 5,630 | 87,81 | 34,58 | 2,539 | 1,477 | 0,749 | 0,723 | 1,411 |
| PET, dùng chung | 5,655 (+0,4%) | 89,13 (+1,5%) | 35,30 (+2,1%) | 2,625 (+3,4%) | 1,567 (+6,1%) | 0,770 (+2,9%) | 0,740 (+2,3%) | 1,415 (+0,2%) |
| **PET, chuyên biệt** | **5,652** (+0,4%) | **89,63** (+2,1%) | **35,40** (+2,4%) | **2,629** (+3,6%) | **1,590** (+7,7%) | **0,767** (+2,4%) | **0,741** (+2,4%) | **1,416** (+0,3%) |
| SPECT, CDDFuse | 5,134 | 59,72 | 22,10 | 3,070 | 0,957 | 0,902 | 0,755 | 1,421 |
| **SPECT, dùng chung (được chọn)** | 5,154 (+0,4%) | 61,20 (+2,5%) | 22,45 (+1,6%) | 3,157 (+2,8%) | 1,351 (+41,1%) | 0,929 (+3,0%) | 0,760 (+0,7%) | 1,428 (+0,5%) |

- **Số trường hợp vượt CDDFuse trên tập kiểm thử:** cấu hình chuyên biệt 23/24, thấp hơn ở SSIM của CT (−0,2%); mô hình dùng chung 24/24. Theo ca, 8/8 chỉ số cao hơn có ý nghĩa thống kê. Theo tiêu chí xác định trước: **đạt**.
- **Mức cải thiện trung bình 8 chỉ số trên tập kiểm thử:** cấu hình chuyên biệt +4,9% ở CT, +2,6% ở PET, +6,6% ở SPECT; mô hình dùng chung +3,4%, +2,4% và +6,6%.
- **Trên 136 ảnh của bài báo:** cao hơn ở 22/24 trường hợp; thấp hơn ở MI của CT (−3,1%) và VIF của CT (−2,1%).
- **Ba mô hình khác cũng được đánh giá trong cùng lần đó, chỉ để báo cáo:** CT chuyên biệt bổ sung dữ liệu ngoài +4,4%, vượt ở 7/8 chỉ số (SSIM −0,3%); PET chuyên biệt chỉ dùng Harvard +2,7%, vượt ở 8/8; SPECT chuyên biệt +10,5%, vượt ở 7/8 (EN −0,2%). Mô hình SPECT chuyên biệt có mức tăng lớn nhất nhưng không được chọn, vì EN đã thấp hơn CDDFuse trên tập kiểm định, trái với tiêu chí xác định trước. Tệp kết quả còn có một mô hình SPECT thử nghiệm khác (`refine-spectm48`), đặt mức mục tiêu thiên về SD và SCD; mô hình này thấp hơn CDDFuse ở MI, VIF, Qabf và SSIM nên không được dùng.
- **Tính nhất quán trên từng lát cắt:** trên tập kiểm định, coi mỗi chỉ số của mỗi lát cắt là một phép so sánh, cấu hình chuyên biệt cao hơn CDDFuse ở 1590/1728 phép so sánh, mô hình dùng chung ở 1635/1728. Cấu hình chuyên biệt có mức tăng trung bình lớn hơn, còn mô hình dùng chung cải thiện đồng đều hơn giữa các lát.
- **Vai trò của việc tách trọng số:** với CT, việc này không cần thiết, vì một mô hình dùng chung có mức mục tiêu theo chỉ số đạt gần bằng mô hình chuyên biệt. Với PET, tách trọng số cải thiện thêm một ít. Số liệu ở Bảng 16, mục 7.
- **12 chỉ số độc lập trên tập kiểm thử:** cao hơn ở 22/36 trường hợp, bằng mô hình dùng chung (22/36).

### 5.4. Kiểm định ngoài

Bộ Harvard có rất ít bệnh nhân, nên ba mô hình dùng chung (lần chạy 1 của mỗi fold) được giữ nguyên và đánh giá thêm trên 66 người từ dữ liệu ngoài: 29 người có CT của ba bệnh viện (SynthRAD2023) và 37 người có PET của Đại học Monash, Úc. Tiêu chí xác định trước: cả ba mô hình vượt CDDFuse ở ít nhất 6/8 chỉ số, EN và SSIM không giảm quá 1%, cường độ nhiễu bàn cờ không tăng quá 5%.

**Bảng 10. Kiểm định ngoài: CDDFuse → mô hình dùng chung (mức thay đổi), và số người có kết quả tốt hơn**

| Chỉ số | CT, 29 người | PET, 37 người |
|---|---|---|
| EN | 4,24 → 4,24 (−0,03%), 14/29 người | 4,99 → 4,93 (−1,1%), 1/37 người |
| SD | 74,46 → 76,39 (+2,6%), 29/29 người | 64,98 → 66,70 (+2,6%), 37/37 người |
| SF | 21,34 → 21,65 (+1,5%), 21/29 người | 16,00 → 17,29 (+8,0%), 37/37 người |
| MI | 2,470 → 2,544 (+3,0%), 26/29 người | 2,974 → 2,958 (−0,6%), 13/37 người |
| SCD | 1,419 → 1,485 (+4,7%), 28/29 người | 1,270 → 1,379 (+8,6%), 37/37 người |
| VIF | 0,559 → 0,578 (+3,3%), 25/29 người | 0,736 → 0,774 (+5,2%), 37/37 người |
| Qabf | 0,598 → 0,619 (+3,6%), 26/29 người | 0,664 → 0,690 (+3,9%), 37/37 người |
| SSIM | 1,599 → 1,614 (+0,9%), 28/29 người | 1,428 → 1,467 (+2,7%), 37/37 người |

- **CT: đạt.** Ba mô hình vượt CDDFuse ở 7–8/8 chỉ số, và ở 7/12 chỉ số độc lập. Mức cải thiện không đồng đều giữa các bệnh viện: ở bệnh viện thứ ba chỉ vượt 5/8, thấp hơn ở EN (−0,7%), MI (−0,7%) và VIF (−4,4%).
- **PET: không đạt.** Ba mô hình vượt ở 6–7/8 chỉ số, nhưng EN giảm 1,1% và cường độ nhiễu bàn cờ tăng 12–29%. EN giảm vì nền ngoài đầu của bộ ảnh này còn nhiễu thiết bị và mô hình làm nền tối hơn. Khi loại nền rồi đánh giá lại thì hai lỗi này không còn, nhưng ba mô hình chỉ vượt ở 6, 6 và 4 trên 8 chỉ số, tức là vẫn không đạt. Mức cải thiện chắc chắn chỉ còn ở MI, VIF và Qabf (2–4%).
- **Nguyên nhân khả dĩ nhất:** bộ Harvard chỉ có 3 ca PET, nên mỗi mô hình chỉ học từ 2 ca. Giả thuyết này được kiểm tra ở mục 5.5.
- **SPECT: chưa thực hiện được,** vì không tìm được bộ dữ liệu MRI–SPECT công khai nào.

### 5.5. Huấn luyện bổ sung dữ liệu ngoài

**Động cơ.** Bộ Harvard chỉ có 3 ca PET và 10 ca CT. Mục 5.4 cho thấy mô hình dùng chung không đạt tiêu chí ở PET của cơ sở khác, một biểu hiện của dịch chuyển miền (domain shift: dữ liệu mới khác dữ liệu huấn luyện). Hướng khắc phục là tăng số bệnh nhân trong tập huấn luyện, không thay đổi kiến trúc. Toàn bộ dữ liệu ngoài lấy từ các bộ công khai.

**Bảng 11. Dữ liệu ngoài được sử dụng**

| | CT–MRI | PET–MRI |
|---|---|---|
| Tập huấn luyện bổ sung | SynthRAD2023 (CC BY-NC 4.0): 120 người, 471 lát cắt, ba bệnh viện ở Hà Lan | Đại học Monash, Úc (OpenNeuro ds003382 và ds002898, CC0): 37 người, 185 lát cắt |
| Tập kiểm định ngoài | SynthRAD2023: 30 người khác, 73 lát cắt, **vẫn thuộc ba bệnh viện trên** | Đại học Kỹ thuật Munich, Đức (ds004513, CC0): 20 người, 60 lát cắt, **cơ sở không có trong tập huấn luyện** |
| Đăng ký ảnh | có sẵn trong bộ dữ liệu | tự thực hiện bằng mã nguồn của nghiên cứu |

- **Tiền xử lý:** lát cắt dày 5 mm; CT dùng cửa sổ não 0–80 HU; PET lấy trung bình 30 phút cuối rồi ánh xạ sang thang màu giả khôi phục từ ảnh Harvard. Các lát CT bị khối xóa khuôn mặt (defacing) cắt vào não được loại bỏ.
- **Đăng ký ảnh (image registration: căn hai ảnh về cùng vị trí) giữa PET và MRI của cùng một người:** phép biến đổi cứng (rigid: chỉ tịnh tiến và xoay), tối đa hóa thông tin tương hỗ chuẩn hóa. Với 37 người của Monash, độ dịch trung vị là 2,8 mm, lớn nhất 13,7 mm. Quy trình giống nhau cho mọi người và hoàn tất trước khi chạy mô hình.
- **Huấn luyện:** kiến trúc, hàm mục tiêu và số bước giữ như mô hình chuyên biệt. Mỗi lô gồm 2 lát Harvard và 2 lát từ dữ liệu ngoài.
- **Đánh giá:** tập kiểm định ngoài được giữ kín và chỉ mở một lần, sau khi mọi mô hình đã huấn luyện xong. Mỗi cấu hình có ba mô hình, ứng với ba fold của Harvard.
- **Hai tiêu chí chấp nhận xác định trước:** (1) trên Harvard, không thấp hơn CDDFuse ở chỉ số nào và giữ ít nhất 90% mức cải thiện của mô hình chỉ dùng Harvard; (2) trên dữ liệu ngoài, cả ba mô hình vượt CDDFuse từ 6/8 chỉ số, EN và SSIM không giảm quá 1%, cường độ nhiễu bàn cờ không tăng quá 5%.

**Bảng 12. Ảnh hưởng của dữ liệu huấn luyện: mức cải thiện trung bình 8 chỉ số so với CDDFuse**

| Cặp | Mô hình và dữ liệu huấn luyện | Tập kiểm định Harvard | Kiểm định ngoài | Số chỉ số vượt của 3 mô hình (/8) | Cường độ nhiễu bàn cờ so với CDDFuse |
|---|---|---|---|---|---|
| CT | dùng chung; Harvard | +3,5%, 8/8 | +2,6% | 7, 8, 8 | −20% đến −13% |
| CT | chuyên biệt; Harvard | +4,9%, 8/8 | +4,6% | 7, 7, 7 | +36% đến +52% |
| CT | **chuyên biệt; Harvard và dữ liệu ngoài** | +4,9%, 7/8 | +5,5% | 8, 8, 8 | −4% đến −2% |
| PET | dùng chung; Harvard | +2,3%, 8/8 | +4,2% | 8, 8, 8 | +8% đến +23% |
| PET | chuyên biệt; Harvard | +2,6%, 8/8 | +0,6% | 6, 3, 8 | +104% đến +145% |
| PET | **chuyên biệt; Harvard và dữ liệu ngoài** | +2,6%, 8/8 | +6,0% | 8, 8, 8 | −19% đến −18% |

- **Huấn luyện bổ sung cải thiện rõ khả năng tổng quát hóa.** Trên dữ liệu ngoài, cả ba mô hình vượt CDDFuse ở 8/8 chỉ số, ở cả CT và PET. Ví dụ ở PET: MI 2,837 → 3,070, SCD 1,385 → 1,500, VIF 0,718 → 0,797.
- **Mô hình chuyên biệt chỉ dùng Harvard tổng quát hóa kém.** Ở PET, mức cải thiện gần như không còn và có một mô hình chỉ vượt ở 3/8 chỉ số. Ở CT, điểm trung bình vẫn tăng nhưng nhiễu bàn cờ mạnh hơn CDDFuse 36–52%. Tập kiểm định Harvard không bộc lộ điều này, nên kiểm định ngoài là cần thiết.
- **Lựa chọn cuối cùng:** PET dùng mô hình bổ sung dữ liệu ngoài vì đạt cả hai tiêu chí. CT dùng mô hình chỉ huấn luyện trên Harvard, vì mô hình bổ sung dữ liệu ngoài có EN trên Harvard thấp hơn CDDFuse (4,180 → 4,174), không đạt tiêu chí thứ nhất. Nếu triển khai ở nhiều bệnh viện thì mô hình CT bổ sung dữ liệu ngoài là lựa chọn phù hợp hơn.

**Hạn chế của thí nghiệm này.** Kết quả đăng ký PET chưa được bác sĩ kiểm tra. Tập kiểm định CT đến từ cùng bệnh viện với tập huấn luyện, nên chỉ chứng minh khả năng tổng quát hóa cho bệnh nhân mới, chưa cho cơ sở mới. 37 người của Monash đã được dùng để đánh giá mô hình dùng chung ở mục 5.4, nên không được tính là bằng chứng ở đây. Dữ liệu này dùng để kiểm định bổ sung, không phải bộ dữ liệu mới để công bố.

## 6. Kiểm tra tính hợp lệ của mức cải thiện

Mô hình được tối ưu trực tiếp trên 8 chỉ số đánh giá, nên điểm cao chưa chắc phản ánh ảnh tốt hơn. Hiện tượng này gọi là khai thác kẽ hở của chỉ số (metric gaming). Hai kiểm tra được thực hiện: quan sát phóng to lát cắt có kết quả kém nhất, và đánh giá bằng các chỉ số không dùng khi huấn luyện.

**Kiểm tra 1: quan sát ảnh phóng to.** Phiên bản đầu tiên vượt CDDFuse ở 24/24 trường hợp, nhưng dọc viền sọ xuất hiện nhiễu bàn cờ, tức là các điểm đen trắng xen kẽ (Hình 8).

![Nhiễu bàn cờ trước và sau khi thêm ràng buộc](../figures/refine_vet_caro.png)

*Hình 8. Góc hộp sọ ở lát CT có kết quả kém nhất của fold 2, phóng to. Hai ảnh bên phải chỉ khác nhau ở ràng buộc chống nhiễu bàn cờ trong hàm mục tiêu.*

- **Nguyên nhân chỉ số không phát hiện được (Hình 9):** SF đo chênh lệch giữa hai điểm kề nhau, nên nhiễu bàn cờ làm SF tăng. NABF và Qabf tìm cạnh bằng bộ lọc Sobel, tức là so hai điểm cách nhau một điểm; trên mẫu bàn cờ, hai điểm này cùng giá trị nên kết quả bằng 0. Kiểm tra bằng đúng mã nguồn đánh giá: thêm nhiễu bàn cờ ±40 mức xám vào một phần tư ảnh thử làm SF tăng từ 1,1 lên 56,5, trong khi Qabf giữ nguyên 0,567 và NABF vẫn gần bằng 0 (0,0003).
- **Cách khắc phục:** đo cường độ dao động sáng tối giữa các điểm kề nhau vượt quá mức có trong hai ảnh nguồn, rồi đưa vào hàm mục tiêu một ràng buộc để đại lượng này không cao hơn CDDFuse.
- **Kết quả:** sau khi huấn luyện lại từ đầu, nhiễu bàn cờ không còn vượt CDDFuse (Bảng 13). Mọi số liệu ở mục 5 thuộc phiên bản đã có ràng buộc.

![Vì sao nhiễu bàn cờ không bị chỉ số phát hiện](../figures/tinh_vet_caro.png)

*Hình 9. Cùng chênh lệch 80 mức xám giữa hai điểm kề nhau, bộ lọc Sobel chỉ phát hiện cạnh thật. Số trong hình là ví dụ minh họa.*

**Bảng 13. Cường độ nhiễu bàn cờ trên tập kiểm định (mức xám, càng thấp càng tốt)**

| Fold | CT | PET | SPECT |
|---|---|---|---|
| 1 | 3,6 → 5,1 → 2,6 | 1,6 → 1,8 → 0,8 | 0,5 → 0,6 → 0,4 |
| 2 | 4,2 → 7,9 → 2,9 | 1,0 → 1,2 → 0,7 | 0,5 → 0,7 → 0,3 |
| 3 | 3,8 → 6,1 → 2,6 | 1,0 → 1,1 → 0,7 | 0,6 → 0,8 → 0,4 |

Mỗi ô ghi theo thứ tự: CDDFuse → không có ràng buộc → có ràng buộc (lần chạy 1 của mỗi fold). Ở cả 9 lần chạy và cả ba cặp phương thức, cường độ này không cao hơn CDDFuse.

**Kiểm tra 2: 12 chỉ số độc lập.** Gộp cả 9 lần chạy, ReSkipFuse vượt CDDFuse ở 25/36 trường hợp (12 chỉ số × 3 cặp phương thức); từng lần chạy đạt từ 21 đến 26. Hai chỉ số thấp hơn ở cả ba cặp phương thức là QSF và PSNR.

- **QSF:** chỉ số này là trị tuyệt đối của độ lệch về độ sắc nét giữa ảnh hợp nhất và ảnh nguồn, nên đúng ra càng thấp càng tốt, trong khi kho mã nguồn quy ước càng cao càng tốt. Báo cáo vẫn đếm theo quy ước cũ vì đã chốt trước khi huấn luyện. Nếu đếm theo chiều đúng, QSF tốt hơn ở cả ba cặp và tổng là 28/36 trường hợp.
- **PSNR:** chỉ số này cao nhất khi ảnh hợp nhất gần với trung bình của hai ảnh nguồn, mà ảnh trung bình thường nhạt và mờ. Vì vậy PSNR giảm khi độ tương phản tăng.

## 7. Nghiên cứu loại bỏ thành phần và độ tin cậy

**Bảng 14. Các thí nghiệm loại bỏ thành phần đã thực hiện**

| Câu hỏi nghiên cứu | Các cấu hình so sánh | Kết quả |
|---|---|---|
| Có cần dự đoán phần dư cho từng điểm ảnh? | hệ số cố định; trường tiếp nhận 1×1; 9×9; U-Net | Bảng 4 |
| Có cần đưa ảnh nguồn vào mô-đun? | chỉ dùng ảnh CDDFuse làm đầu vào | Bảng 15 |
| Có cần ưu tiên chỉ số cải thiện ít nhất? | tối ưu trung bình các chỉ số | Bảng 15 |
| Có cần hàm mục tiêu mới? | hàm mất mát của CDDFuse; 10 cấu hình khác | Bảng 15, 17 |
| Có cần mô-đun tinh chỉnh? | huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới | Bảng 15 |
| Ràng buộc chống nhiễu bàn cờ có tác dụng? | bỏ ràng buộc | Bảng 13 |
| Có cần mô hình chuyên biệt, mức mục tiêu theo chỉ số? | bốn tổ hợp | Bảng 16 |
| Có cần huấn luyện bổ sung dữ liệu ngoài? | chỉ Harvard; Harvard và dữ liệu ngoài | Bảng 12 |

### 7.1. Tác dụng của từng thành phần

Mỗi dòng của Bảng 15 chỉ thay đổi một thành phần. Dòng nào đo trong điều kiện khác thì được ghi chú trong ngoặc.

**Bảng 15. Kết quả khi bỏ hoặc thay từng thành phần (fold 1)**

| Thay đổi | Vượt CDDFuse (/24) | Tỷ lệ cận trên |
|---|---:|---|
| **Cấu hình đầy đủ** | **24** | **69%** |
| Hệ số cố định thay cho phần dư học được (tốt nhất trong 80 cấu hình) | 15 | 3% |
| Bỏ mô-đun tinh chỉnh, huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới (20.000 bước, gộp fold 1 và 2; cấu hình đầy đủ ở đó đạt 24 trường hợp, 67%) | 22 | 57% |
| Trường tiếp nhận 1×1 thay cho 9×9 (đo trước khi có ràng buộc chống nhiễu bàn cờ) | 20 | 32% |
| Đầu vào chỉ có ảnh CDDFuse, không có ảnh nguồn | 21 | 20% |
| Tối ưu trung bình các chỉ số thay cho chỉ số cải thiện ít nhất | 14 | < 0% |
| Hàm mất mát của CDDFuse thay cho hàm mục tiêu mới | 10 | < 0% |

Ngưỡng xác định trước để coi một thành phần là cần thiết: khi bỏ đi thì mất ít nhất 3 trường hợp hoặc 10 điểm phần trăm tỷ lệ cận trên. Mô-đun tinh chỉnh không qua ngưỡng này, nên chưa thể kết luận nó là thành phần bắt buộc.

### 7.2. Trọng số chuyên biệt và mức mục tiêu theo chỉ số

Mô hình dùng chung và mô hình chuyên biệt khác nhau ở hai yếu tố: trọng số và mức mục tiêu. Thí nghiệm này tách riêng tác dụng của từng yếu tố bằng bốn tổ hợp. Mỗi tổ hợp được huấn luyện ở cả ba fold và đánh giá trên 72 lát kiểm định của mỗi cặp phương thức. Mỗi ô ghi mức cải thiện trung bình 8 chỉ số và số chỉ số vượt CDDFuse.

**Bảng 16. Tách riêng tác dụng của trọng số và mức mục tiêu**

| Trọng số; mức mục tiêu | CT | PET | SPECT |
|---|---|---|---|
| Dùng chung; mức đồng nhất | +3,5%, 8/8 | +2,3%, 8/8 | +4,5%, 8/8 |
| Chuyên biệt; mức đồng nhất | +3,4%, 8/8 | +2,6%, 8/8 | +5,2%, 8/8 |
| Dùng chung; mức theo chỉ số | +4,9%, 8/8 | +2,3%, 8/8 | +7,6%, 7/8 |
| Chuyên biệt; mức theo chỉ số | +4,9%, 8/8 | +2,6%, 8/8 | +7,8%, 7/8 |

Dòng 1 là mô hình dùng chung ở mục 5.1 và 5.2. Mức mục tiêu theo chỉ số trong bảng gồm cả thay đổi 2 và 3 ở mục 5.3; tác dụng của từng thay đổi chưa được tách riêng. Mô hình PET được chọn không dùng hai thay đổi này, nên dòng 2 và dòng 4 của PET là cùng một mô hình. Ngưỡng xác định trước: mô hình dùng chung phải đạt từ 90% mức cải thiện của mô hình chuyên biệt thì mới được kết luận là không cần tách trọng số.

- **CT và SPECT: yếu tố quyết định là mức mục tiêu theo chỉ số.** Mô hình dùng chung với mức mục tiêu theo chỉ số đạt 98% ở CT và 97% ở SPECT so với mô hình chuyên biệt. Mức cải thiện trung bình tăng ở cả ba fold khi chuyển sang mức mục tiêu này.
- **PET: tách trọng số cải thiện thêm một ít.** Mô hình dùng chung ở dòng 3 chỉ đạt 89%, ngay dưới ngưỡng. Khi giữ nguyên hàm mục tiêu và chỉ tách trọng số (dòng 1 và dòng 2), mô hình chuyên biệt cao hơn ở cả ba fold.
- **Đánh đổi ở SPECT:** mức mục tiêu theo chỉ số làm EN thấp hơn CDDFuse (−0,3% với mô hình dùng chung, −0,2% với mô hình chuyên biệt), nên không được chọn.
- **Hướng cần thử tiếp:** mô hình SPECT chuyên biệt với mức mục tiêu đồng nhất vượt CDDFuse ở 8/8 chỉ số và cao hơn mô hình dùng chung ở cả ba fold. Kết quả này có sau khi tập kiểm thử đã được sử dụng, nên lựa chọn cuối cùng không thay đổi và mô hình này không được đánh giá trên tập kiểm thử.

### 7.3. Ảnh hưởng của dữ liệu huấn luyện

Mục 5.5 so sánh cùng một thiết kế khi chỉ dùng Harvard và khi bổ sung dữ liệu ngoài. Việc bổ sung hầu như không đổi điểm trung bình trên Harvard (EN của CT giảm từ +0,2% xuống −0,2%), nhưng quyết định kết quả trên dữ liệu ngoài.

### 7.4. Tính lặp lại và ý nghĩa thống kê

- **Mô hình dùng chung:** cả 9 lần chạy đều đạt 24/24 trường hợp; tiêu chí xác định trước là từ 18 trở lên. Không thấy kết quả phụ thuộc vào hạt giống ngẫu nhiên hay cách chia fold.
- **Mô hình CT chuyên biệt:** huấn luyện lại với hạt giống khác cho mức cải thiện trung bình +5,0%, so với +4,9% ở lần đầu; cả hai lần đều vượt CDDFuse ở 8/8 chỉ số.
- **Kiểm định theo ca:** gộp cả 3 fold có 28 ca. SD, SF, MI, SCD, VIF và Qabf cao hơn ở cả 28 ca (p < 0,0001 với từng chỉ số). EN cao hơn ở 25/28 ca, p = 0,0001. SSIM cao hơn ở 27/28 ca, p < 0,0001. Mỗi ca lấy trung bình các lát cắt và các lần chạy trước khi kiểm định, vì các lát của cùng một ca không độc lập với nhau.
- **So với các phép xử lý ảnh không cần học:** 5 phép (trộn ảnh nguồn, làm nét, hiệu chỉnh gamma, cộng chi tiết, tăng sáng theo ảnh nguồn) được thử với tổng cộng 20 mức. Mức tốt nhất chỉ vượt CDDFuse ở 17/24 trường hợp, dù được chọn ngay trên các lát dùng để đánh giá.
- **Tiêu chí xác định trước khi có kết quả:** chính các tiêu chí này đã loại cấu hình U-Net (mục 8), nên kết quả báo cáo không phải là lựa chọn sau khi xem số liệu.

### 7.5. Những điều chưa được chứng minh

- **Giá trị chẩn đoán.** Chưa có bác sĩ đánh giá ảnh hợp nhất.
- **Sự cần thiết của mô-đun tinh chỉnh.** Huấn luyện lại toàn bộ CDDFuse bằng cùng hàm mục tiêu cũng đạt 22/24 trường hợp, và mức chênh chưa tới ngưỡng xác định trước. Hiện chỉ có thể kết luận mô-đun là cách nhẹ hơn và giữ được EN.
- **Khả năng tổng quát hóa của CT cho cơ sở mới.** Người trong tập kiểm định ở mục 5.5 là người mới nhưng thuộc ba bệnh viện có trong tập huấn luyện. PET đã được thử ở một cơ sở mới và đạt khi huấn luyện bổ sung dữ liệu ngoài.
- **Khả năng tổng quát hóa của SPECT.** Chưa tìm được bộ dữ liệu công khai nào để thử.

## 8. Các hướng đã thử và loại bỏ

**Bảng 17. Các hướng đã thử trên fold 1**

| Cấu hình | Vượt CDDFuse (/24) | Kết luận |
|---|---:|---|
| **A. Tinh chỉnh (fine-tune) CDDFuse với các hàm mất mát khác nhau** (10 cấu hình, 3.000 bước) | | |
| Hàm mất mát của giai đoạn trước, có Module D | 16 | Mốc so sánh của hướng A |
| Hàm mất mát của giai đoạn trước, không Module D | 16 | Module D không tạo khác biệt đo được |
| Hàm mất mát của giai đoạn trước, huấn luyện cả bộ mã hóa | 17 | Tốt nhất hướng A, chưa đạt yêu cầu |
| Hàm mất mát theo hướng cạnh và độ sáng | 10 | Loại: tăng SCD nhưng giảm MI, VIF của SPECT |
| 6 cấu hình còn lại | 9–15 | Không cấu hình nào tốt hơn |
| **B. Thêm U-Net sau CDDFuse** (3.000–9.000 bước) | | |
| Cấu hình đầu, 3.000 bước | 20 | Cao hơn rõ rệt so với hướng A |
| Huấn luyện 9.000 bước | 22 | Thấp hơn CDDFuse ở EN, SSIM của PET |
| Tăng trọng số cho chỉ số cải thiện ít nhất | 23 | Nhiều trường hợp hơn, nhưng mức cải thiện nhỏ |
| Bỏ ràng buộc NABF | 20 | NABF tăng (xấu đi) 24–36% |
| **C. Thêm U-Net sau CDDFuse** (20.000 bước, số kênh gấp đôi) | | |
| Dự đoán trực tiếp giá trị điểm ảnh | 24 | Không đạt bước xác nhận vì huấn luyện không ổn định |
| Dự đoán bản đồ hệ số, có ảnh mẫu | 24 | Gần bằng cấu hình trên, phức tạp hơn |
| Dự đoán bản đồ hệ số | 22 | Thấp hơn CDDFuse ở SF của CT và MI của SPECT |
| **D. Huấn luyện lại toàn bộ CDDFuse bằng hàm mục tiêu mới, không thêm mô-đun** | | |
| 5.000 bước | 21 | Thấp hơn CDDFuse ở EN của PET, SPECT và SSIM của PET |
| 20.000 bước, không có ràng buộc chống nhiễu bàn cờ | 21 | Loại: nhiễu bàn cờ trên CT mạnh gấp 3 lần CDDFuse |
| 20.000 bước, có ràng buộc chống nhiễu bàn cờ | 22 | Cùng hàm mục tiêu với ReSkipFuse: thấp hơn CDDFuse ở EN của PET (−1,1%) và SPECT (−1,8%). Tỷ lệ cận trên 57% so với 67% của ReSkipFuse (gộp fold 1 và 2) |
| **E. Thêm mô-đun 4 lớp tích chập (ReSkipFuse)** (20.000 bước) | | |
| Không có ràng buộc chống nhiễu bàn cờ | 24 | Loại: ảnh có nhiễu bàn cờ (mục 6) |
| **Có ràng buộc chống nhiễu bàn cờ** | **24** | **Được chọn** |

Hướng A có thêm hệ số λ, là hệ số cộng ảnh nguồn ở bộ giải mã. Số trong bảng lấy λ tốt nhất, chọn ngay trên các lát cắt này nên hơi lạc quan. "Có ảnh mẫu" nghĩa là mạng được huấn luyện trước để bắt chước các ảnh đã tối ưu trực tiếp từng điểm ảnh, rồi mới chuyển sang hàm mục tiêu mới. Các hướng B, C và hai dòng đầu của hướng D được huấn luyện khi chưa có ràng buộc chống nhiễu bàn cờ.

**Lý do không chọn U-Net.** Cấu hình U-Net đầu tiên có 1,10 triệu tham số. Cấu hình này có lần đạt 24/24 trường hợp, nhưng 5 trong 12 lần huấn luyện dài thất bại, và ở fold 2 chỉ đạt 7/24. Mười lần chạy có nhật ký từng bước cho thấy:

- **Nguồn gây mất ổn định là các tầng sâu của U-Net.** Sau một bước cập nhật, đầu ra của phần này tăng đột ngột 6–20 lần. Hiện tượng gradient tăng đột biến (gradient spike) xuất hiện ở 6/10 lần chạy, với cả số thực 16 bit và 32 bit.
- **Các tầng sâu không đóng góp vào kết quả.** Ở các lần chạy tốt, phần này cho đầu ra toàn số 0. Kết quả 24/24 do 4 lớp còn lại tạo ra; tách riêng 4 lớp này thì ảnh đầu ra trùng khít.
- **Bỏ các tầng sâu thì hết hiện tượng này.** Với cùng tốc độ học, gradient của cấu hình 4 lớp chưa lần nào vượt 6 lần mức thường, trong khi U-Net tăng từ 40 lần trở lên.
- **Phần chưa được quan sát trực tiếp:** không lần nào trong 10 lần chạy này kết thúc bằng ảnh trắng hoàn toàn như ở fold 2, nên quan hệ nhân quả giữa gradient tăng đột biến và lần thất bại đó vẫn là suy luận.

## 9. So sánh với các phương pháp khác

Mỗi phương pháp được so với CDDFuse trên cùng tập ảnh. FILM, EMMA, ReFusion, GIFNet và MATR chạy bằng trọng số do tác giả công bố; các phương pháp còn lại dùng kết quả có sẵn trong kho mã nguồn.

**Bảng 18. Số trường hợp vượt CDDFuse trên tổng số 24**

| Phương pháp | 68 ảnh kiểm thử | 136 ảnh của bài báo |
|---|---:|---:|
| **ReSkipFuse** | **24** | **24** |
| CMMDL | 13 | – |
| MFS-Fusion | 12 | – |
| FILM (ICML 2024) | 12 | 10 |
| MBHFuse (chỉ có 29 ảnh) | 11 | – |
| GeSeNet | 9 | – |
| EMMA (CVPR 2024) | 8 | 8 |
| MMIF-INet | 8 | – |
| ReFusion | 7 | 7 |
| GIFNet (CVPR 2025) | 5 | 6 |
| MATR (TIP 2022) | 5 | 6 |

Dấu "–" là chưa đánh giá. 11 phương pháp khác có đủ kết quả ba cặp phương thức trong kho mã nguồn chỉ đạt 1–7 trường hợp. Cần lưu ý: các phương pháp này không được tối ưu theo 8 chỉ số đánh giá, còn ReSkipFuse thì có, nên phép so sánh có lợi cho ReSkipFuse.

Hai phương pháp được chạy thêm từ mã nguồn và trọng số công khai, trên cả 72 ảnh kiểm thử: MMIF-INet, khi đánh giá trực tiếp trên ảnh xám, vượt CDDFuse ở 10/24 trường hợp; DSPFusion (IEEE TIP 2026) vượt ở 7/24. DSPFusion được thiết kế cho ảnh hồng ngoại và ảnh khả kiến, không có phiên bản y tế, nên kết quả này chỉ để tham khảo.

EN của FILM, EMMA và ReFusion cao hơn CDDFuse chủ yếu vì nền ảnh không đen hoàn toàn. Khi đưa nền về đen, EN của FILM ở CT giảm từ 5,66 xuống 4,76, bằng CDDFuse (đo trên ảnh của bài báo).

**Bảng 19. So sánh với mô hình cuối của giai đoạn trước (AsymD-Comb-WAvg-SML) trên 68 ảnh kiểm thử**

| Mô hình | CT | PET | SPECT | Trường hợp vượt CDDFuse |
|---|---|---|---|---:|
| Mô hình cuối của giai đoạn trước | +3,5% (4/8) | −0,6% (4/8) | +1,3% (5/8) | 13/24 |
| ReSkipFuse, mô hình dùng chung | +3,4% (8/8) | +2,4% (8/8) | +6,6% (8/8) | 24/24 |
| ReSkipFuse, cấu hình chuyên biệt | +4,9% (7/8) | +2,6% (8/8) | +6,6% (8/8) | 23/24 |

Mỗi ô ghi mức cải thiện trung bình 8 chỉ số so với CDDFuse; trong ngoặc là số chỉ số vượt CDDFuse.

- **Cấu hình chuyên biệt so với mô hình giai đoạn trước:** ở cả ba cặp phương thức, cao hơn ở EN, SD, SCD và SSIM; thấp hơn ở MI, VIF và Qabf. Kết quả của SF tùy cặp phương thức.
- **Mô hình giai đoạn trước thấp hơn CDDFuse từ 1% trở lên ở 10 trường hợp:** EN của CT (−1,8%), SD của CT (−2,0%), SCD của CT (−7,1%), SSIM của CT (−2,2%), EN của PET (−2,2%), SD của PET (−4,0%), SCD của PET (−20,7%), SSIM của PET (−2,9%), EN của SPECT (−2,9%), SCD của SPECT (−5,0%).
- **Điều kiện so sánh có lợi cho mô hình giai đoạn trước:** mô hình này đã được huấn luyện trên các lát cắt khác của chính những bệnh nhân trong tập kiểm thử, còn ReSkipFuse thì không.

## 10. Hạn chế

- **Hàm mục tiêu trùng với chỉ số đánh giá.** Vì vậy kết quả cần luôn được đọc kèm 12 chỉ số độc lập. Nhiễu bàn cờ ở mục 6 cho thấy rủi ro là có thật; chưa thể khẳng định đã loại bỏ hết mọi kẽ hở.
- **EN và SSIM có dư địa hẹp.** Kể cả khi tối ưu trực tiếp từng điểm ảnh mà vẫn giữ các chỉ số khác, hai chỉ số này chỉ tăng khoảng 0,6–1,9% (Bảng 3). Vì vậy không thể kỳ vọng mức cải thiện lớn ở cả 8 chỉ số.
- **Đóng góp của SPECT vào ảnh hợp nhất còn thấp.** Trung bình ba fold, SPECT đóng góp khoảng 4,7% trong ảnh của CDDFuse và 5,7% trong ảnh của ReSkipFuse, phần còn lại là MRI. Màu của SPECT được ghép lại ở bước sau nên người xem vẫn thấy màu.
- **Chi tiết yếu trên CT bị giảm.** Độ dốc trung bình (AG, average gradient), không thuộc 8 chỉ số của bài báo, giảm ở CT: CDDFuse 8,76, mô hình dùng chung 8,36 (−4,5%), mô hình chuyên biệt 8,42 (−3,9%). Trên tập kiểm định, khoảng một phần tư mức giảm là do bớt nhiễu ở vùng hai ảnh nguồn vốn phẳng; phần còn lại là các chi tiết yếu (độ dốc 5–20 mức xám) bị mờ thật. Ở PET, AG thay đổi +0,3% với mô hình dùng chung và +0,2% với mô hình chuyên biệt; ở SPECT +1,0% với mô hình dùng chung.
- **Một số điểm ảnh sáng hơn cả hai ảnh nguồn.** Tỷ lệ điểm trong vùng đầu sáng hơn cả hai ảnh nguồn trên 12 mức xám (72 ảnh kiểm thử): ở CT, CDDFuse 0,2%, mô hình dùng chung 0,4%, mô hình chuyên biệt 6,4%; ở PET lần lượt 6,0%, 8,2% và 9,8%; ở SPECT, CDDFuse 0,1% và mô hình dùng chung 0,4%. Các vùng này vốn đã sáng và được làm sáng thêm; không quan sát thấy chi tiết lạ hay vùng bão hòa trắng, nhưng đây là một phần của mức tăng SD và SCD.
- **PET được chuyển sang ảnh xám trước khi hợp nhất.** PET là ảnh màu giả, trong đó màu đỏ thể hiện hoạt động mạnh hơn màu vàng. Khi chuyển sang ảnh xám, vùng vàng có giá trị khoảng 208 còn vùng đỏ chỉ khoảng 93, nên mạng không nhận biết được thứ tự này. CDDFuse cũng có hạn chế tương tự. Muốn khắc phục phải thay đổi cách biểu diễn PET ở đầu vào.
- **Số bệnh nhân ít.** Tập kiểm định của fold 1 chỉ có 2 ca CT, 1 ca PET và 5 ca SPECT. Toàn bộ tập kiểm thử PET chỉ có 3 ca.
- **Số vòng thí nghiệm vượt kế hoạch.** Kế hoạch chỉ cho thêm một vòng cải tiến, nhưng thực tế có thêm hai vòng: cấu hình 4 lớp, vì U-Net không đạt; và ràng buộc chống nhiễu bàn cờ, vì lỗi quan sát thấy trong ảnh. Đổi lại, bước xác nhận chặt hơn với 9 lần chạy thay vì 2.
- **Tốc độ học (learning rate) được chọn sát ngưỡng.** Hai tốc độ học cho giá trị mất mát 0,00522 và 0,00724 trên tập huấn luyện; quy tắc xác định trước là chênh dưới 0,002 thì chọn tốc độ thấp hơn. Cấu hình với tốc độ thấp đạt 23/24 trường hợp.
- **Chưa có đánh giá lâm sàng.** Chỉ số tăng chưa chứng minh ảnh có ích hơn khi chẩn đoán.

## 11. Hướng phát triển

1. Tổ chức đánh giá mù (blind evaluation): bác sĩ so ảnh của CDDFuse và ảnh của ReSkipFuse mà không được biết ảnh nào thuộc mô hình nào.
2. Đăng ký lại PET của dữ liệu ngoài bằng phần mềm chuẩn (SPM hoặc ANTs), báo cáo độ lệch giữa hai cách, và nhờ bác sĩ kiểm tra khoảng 20 cặp ảnh.
3. Tìm thêm dữ liệu SPECT–MRI của cơ sở khác để kiểm định ngoài.

**Tài liệu kèm theo trong kho mã nguồn:** điểm từng ảnh ở `results_v2/phase2/` (giải thích từng tệp trong `results_v2/phase2/README.md`), mã nguồn ở `models/MMIF-CDDFuse/module_r/`. Trong mã nguồn và bảng điểm, ReSkipFuse mang tên nội bộ: mô hình dùng chung là `refine-clean48`, mô hình CT chuyên biệt là `refine-ct48`, mô hình PET chuyên biệt có dữ liệu ngoài là `refine-petmore48`.
