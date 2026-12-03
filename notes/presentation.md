# Kịch bản video 5 phút — SVM & Kernel Methods

Kịch bản đọc cho cả 17 slide, tối đa 5 phút. Phần A và D được rút gọn từ kịch bản của Kỳ (`KichbanthuyettrinhSlide810.pdf`) và Hoài (`Kich_ban_thuyet_trinh_5phut_Phan_D.docx`); phần Mở đầu, B và C viết lại theo slide.

## Cách dùng

- Chỉ đọc phần chữ thường. *(Chữ nghiêng trong ngoặc)* là gợi ý thao tác, không đọc.
- Lời đọc khoảng 760 tiếng. Ở tốc độ 170 tiếng/phút, rõ chữ, cộng khoảng 1 giây chuyển mỗi slide, cả video khoảng 4:45, còn dư cho ngắt nghỉ.
- Thời lượng ghi ở mỗi slide là thời gian để slide đó trên màn hình. Nếu bản ghi vẫn dài, đọc nhanh hơn một chút ở slide 6 và 9 (nhiều chữ nhất) thay vì cắt ý.
- Cột "Người đọc" là gợi ý nếu mỗi người tự thu phần của mình; một người đọc cả bài cũng được, nội dung không đổi.

| # | Slide | Người đọc | Thời lượng |
| --- | --- | --- | --- |
| 1–2 | Bìa, Tổng quan | Hoàng | 0:24 |
| 3–5 | Nền tảng SVM & kernel | Hoàng | 1:00 |
| 6–7 | B – Lý thuyết | Hoàng | 0:46 |
| 8–10 | A – Cài đặt, C5 | Kỳ | 0:53 |
| 11–12 | C – C4, leave-one-out bound | Hoàng | 0:32 |
| 13–15 | D – Phân loại gạo | Hoài | 0:48 |
| 16–17 | Kết luận, Cảm ơn | Hoài | 0:22 |
| | **Tổng** | | **4:45** |

---

## Mở đầu

### Slide 1 — Bìa · 0:10

Xin chào thầy và các bạn. Nhóm em gồm Hoàng, Kỳ và Hoài, xin trình bày Đề tài 4: SVM và Kernel Methods.

### Slide 2 — Bốn phần của dự án · 0:14

*(Lướt qua bốn thẻ.)*

Dự án có bốn phần: B chứng minh lý thuyết, A tự cài đặt thư viện svmlib, C làm thực nghiệm, và D dùng svmlib phân loại gạo Việt Nam. Trước hết là SVM và kernel.

---

## Nền tảng SVM & kernel

### Slide 3 — SVM: margin rộng nhất · 0:22

*(Chỉ đường mờ, rồi đường đậm và các điểm khoanh tròn.)*

Có nhiều đường tách được hai lớp, nhưng SVM chọn đường cách xa cả hai lớp nhất, tức margin rộng nhất, nên chịu nhiễu tốt hơn. Đường này chỉ phụ thuộc vài điểm sát mép, gọi là support vectors. Với dữ liệu nhiễu, soft margin cho phép vài điểm lấn vào margin nhưng bị phạt theo tham số C.

### Slide 4 — Nâng dữ liệu lên không gian mới · 0:18

*(Chỉ hình trái, rồi hình phải.)*

Nếu không tách thẳng được thì sao? Ở đây lớp cam nằm hai bên lớp xanh. Thêm tọa độ x bình phương, lớp cam được nâng lên, và một đường ngang tách được hai lớp. Đó là ý tưởng của kernel: đưa dữ liệu lên không gian nhiều chiều hơn.

### Slide 5 — Kernel trick · 0:20

*(Chỉ bảng, rồi hình đường tròn.)*

Thực ra SVM chỉ cần biết hai điểm giống nhau đến đâu, đo bằng hàm kernel K, nên không cần tính tọa độ mới. Đó là kernel trick. Khi dự đoán, các support vector bỏ phiếu, càng giống thì phiếu càng nặng, và ở đây ta được đường phân chia hình tròn.

---

## Phần B – Lý thuyết

### Slide 6 — Dual và điều kiện KKT · 0:25

*(Chỉ khung Primal, Dual, rồi bảng KKT.)*

Phần B có sáu chứng minh. B1: bài toán max-margin là quadratic program lồi, nghiệm duy nhất. B2: trong bài toán dual, dữ liệu chỉ xuất hiện qua kernel, nên đổi kernel không phải đổi thuật toán. Điều kiện KKT chia mẫu thành ba nhóm: ngoài margin, trên margin, và vi phạm margin. B3: soft-margin SVM chính là hinge loss có regularization.

### Slide 7 — Representer theorem, kernel hợp lệ, C1–C2 · 0:21

*(Lướt ba thẻ, rồi dòng chú thích cuối.)*

B4, representer theorem: dù không gian vô hạn chiều, nghiệm chỉ cần n hệ số. B5: Gaussian kernel là kernel hợp lệ. Bài XOR ở C2 không tách thẳng được, nhưng polynomial kernel bậc hai tách được. Đáp số giải tay C1, C2 đều được code kiểm chứng lại.

---

## Phần A – Cài đặt

### Slide 8 — SMO và DCD · 0:19

*(Chỉ cột SMO, rồi cột DCD.)*

Thư viện svmlib có hai thuật toán. SMO dùng cho mọi kernel: mỗi bước cập nhật cặp hai biến vi phạm KKT nhiều nhất bằng công thức đóng. DCD chỉ dùng cho linear kernel, cập nhật từng biến một nên rất nhanh khi dữ liệu lớn.

### Slide 9 — Đối chiếu LIBSVM và C5 · 0:27

*(Chỉ bốn ô số, rồi bảng bên phải.)*

So với LIBSVM, svmlib đạt 48 trên 48 test case, support vector và dự đoán trùng hoàn toàn. Bài C5: với 10.000 mẫu, SMO mất 27,6 giây, DCD chỉ 0,32 giây. Lưu ý DCD dừng ở 1.000 epoch, nên đây là so tốc độ, chưa phải so hội tụ.

### Slide 10 — Multiclass, Platt scaling, Kernel Ridge · 0:07

*(Lướt ba thẻ.)*

Thư viện còn có multiclass, Platt scaling để ra xác suất, và Kernel Ridge Regression.

---

## Phần C – Thực nghiệm

### Slide 11 — Ảnh hưởng của C và γ · 0:20

*(Chỉ heatmap, rồi hai ô số.)*

Bài C4 khảo sát C và gamma của RBF SVM. Chọn tham số bằng nested cross-validation, test error đạt 7% trên moons và 1,9% trên breast cancer. Kết quả khớp lý thuyết: gamma quá lớn thì mô hình chỉ ghi nhớ dữ liệu train.

### Slide 12 — Leave-one-out bound · 0:12

*(Chỉ số 62/62, rồi công thức.)*

B6 nói leave-one-out error không vượt quá tỉ lệ support vector. Bound đúng ở cả 62 trên 62 cấu hình, nhưng còn khá lỏng.

---

## Phần D – Ứng dụng

### Slide 13 — Dữ liệu và pipeline · 0:19

*(Lướt bốn bước pipeline, rồi hai thẻ dưới.)*

Phần D phân loại năm giống gạo. Nhóm chụp ba phiên, tách được 7.871 hạt, mỗi hạt 37 feature về hình dạng, màu sắc và texture. Train trên hai phiên, test trên phiên còn lại để tránh rò rỉ ánh sáng.

### Slide 14 — Kết quả · 0:17

*(Chỉ dòng Linear SVM, rồi dòng ngưỡng 0,8.)*

Linear SVM của svmlib tốt nhất, đạt 74,6%. Chỉ giữ hạt có xác suất Platt từ 0,8 trở lên thì accuracy lên 89,1%, vẫn giữ được nửa số hạt.

### Slide 15 — Confusion matrix và ablation · 0:12

*(Chỉ ô Nếp, hai cặp nhầm, rồi dòng "Tất cả".)*

Nếp gần như không bị nhầm. Lỗi dồn vào hai cặp giống gần nhau: Bắc Hương với Tám Hải Hậu, và ST21 với ST25.

---

## Kết luận

### Slide 16 — Kết luận và hạn chế · 0:18

*(Chỉ cột Đạt được, rồi cột Hạn chế.)*

Tóm lại, nhóm đã chứng minh đủ lý thuyết, tự cài đặt svmlib khớp LIBSVM, kiểm chứng bằng thực nghiệm và áp dụng vào dữ liệu thật. Hạn chế: bound còn lỏng, C5 chưa chạy đến hội tụ, và giống gạo gần nhau còn khó tách.

### Slide 17 — Cảm ơn · 0:04

Cảm ơn thầy và các bạn đã theo dõi.
