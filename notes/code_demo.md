# Kịch bản video demo code — SVM & Kernel Methods

Toàn bộ demo chạy bằng một lệnh `make demo` ở thư mục gốc repo. Lệnh chạy lần lượt phần A → C → D; mỗi bước in một dòng tiêu đề màu vàng, ngay dưới là lệnh Python đang chạy. Lời dẫn bên dưới đi theo đúng các tiêu đề đó.

## Chuẩn bị trước khi quay

1. Cần `uv`. Chạy thử `make demo` một lần trước khi quay để uv tải sẵn các gói (pandas, OpenCV, scikit-image, pytest) và Numba biên dịch sẵn; lần quay thật sẽ không phải chờ tải.
2. Xóa bản chạy thử: `make clean-demo`.
3. Mở terminal ở thư mục gốc repo, chữ to, cửa sổ rộng (bảng A4 khá ngang).

`make demo` không ghi đè gì trong repo: mọi thứ chạy trong bản sao `build/demo/`, nên CSV và hình đã dùng trong báo cáo giữ nguyên.

| Bước | Tiêu đề trên màn hình | Thời gian chạy |
| --- | --- | --- |
| 0 | (giới thiệu repo) | — |
| 1 | A4 · 48 test đối chiếu svmlib với LIBSVM | ~15 s |
| 2 | A1 + A3 · Hội tụ SMO · multiclass · Platt scaling | ~10 s |
| 3 | A4 · Bảng sai lệch svmlib so với LIBSVM | ~5 s |
| 4 | C1–C3 · Kiểm tra đáp án giải tay | ~2 s |
| 5 | C4 · Ảnh hưởng của C và gamma | ~5 s |
| 6 | C5 · Tốc độ SMO và DCD | ~1 phút |
| 7 | D · Tách hạt, trích feature | ~30 s |
| 8 | D · Train và đánh giá | ~1–1,5 phút |
| 9 | `make figures` (xem hình) | — |

Bước 6 và 8 chạy lâu nhất: khi dựng video, tua nhanh đoạn chờ hoặc cắt bớt, lời dẫn vẫn khớp.

---

## Bước 0 — Giới thiệu repo

*(Màn hình: terminal ở thư mục gốc. Gõ `ls` rồi Enter.)*

Đây là repo của nhóm. Thư mục `svmlib` là thư viện SVM nhóm tự viết, gồm SMO, DCD, Kernel Ridge, multiclass và Platt scaling. `tests` là bộ test đối chiếu với LIBSVM, `experiments` là các thí nghiệm phần A và C, còn `rice` là phần ứng dụng phân loại gạo. Toàn bộ được chạy bằng một lệnh: `make demo`.

*(Gõ `make demo` rồi Enter.)*

## Bước 1 — A4 · 48 test đối chiếu với LIBSVM

*(Màn hình: các dấu chấm chạy, kết thúc bằng `48 passed`.)*

Bước đầu tiên kiểm tra svmlib có đúng không. 48 test so sánh svmlib với LIBSVM, thư viện mà scikit-learn dùng bên trong: cùng dữ liệu, cùng tham số, phải ra cùng tập support vector, cùng dự đoán và cùng hàm mục tiêu. Kết quả: 48 trên 48 test đều đạt.

## Bước 2 — A1 + A3 · Hội tụ SMO, multiclass, Platt scaling

*(Màn hình: các dòng `[PASS]` và `[SAVED] …A1_convergence.pdf`, `…A3_calibration.pdf`.)*

Bước này vẽ đồ thị hội tụ của SMO và kiểm tra các phần mở rộng. Multiclass với năm lớp chạy được theo cả One-vs-One và One-vs-Rest. Dòng Binary Platt cho thấy Platt scaling giảm Brier score từ 0,079 xuống 0,051, tức xác suất dự đoán sát thực tế hơn.

## Bước 3 — A4 · Bảng sai lệch so với LIBSVM

*(Màn hình: bảng nhiều dòng, dòng cuối `Max rel_diff_D = 7.69e-12, Min pred_match = 100.00%`.)*

Đây là bảng chi tiết của phần A4, trên bốn bộ dữ liệu, ba kernel và ba giá trị C. Cột `sv_sym_diff` bằng 0 ở mọi dòng, nghĩa là tập support vector trùng hoàn toàn. Dòng cuối: sai lệch lớn nhất của hàm mục tiêu chỉ cỡ 10 mũ trừ 12, và dự đoán khớp 100%.

## Bước 4 — C1–C3 · Kiểm tra đáp án giải tay

*(Màn hình: ba khối C1, C2, C3, toàn dòng `[OK]`, cuối cùng `All checks passed.`)*

Phần C có ba bài giải tay, và script này kiểm tra lại bằng số. C1: SMO và LIBSVM đều ra w bằng (1, 1), b bằng trừ 1, đúng đáp số giải tay. C2: bài XOR không tách tuyến tính được, nhưng với polynomial kernel bậc hai, hàm quyết định đúng bằng trừ x1 x2. C3: hàm khoảng cách không phải kernel hợp lệ, vì Gram matrix có trị riêng âm.

## Bước 5 — C4 · Ảnh hưởng của C và gamma

*(Màn hình: một dòng `Figures written to report/figures/C4_*.pdf (gamma* = …)`.)*

Bài C4 khảo sát C và gamma của RBF SVM, tổng cộng khoảng 25.000 lần huấn luyện, mất vài phút. Trong demo, script vẽ lại các hình từ kết quả đã lưu; muốn chạy lại từ đầu thì dùng `make demo-full`. Tham số được chọn là gamma bằng 1 trên moons và 0,01 trên breast cancer, khớp với heatmap trong báo cáo.

## Bước 6 — C5 · Tốc độ SMO và DCD

*(Màn hình: từng dòng `n=… | DCD | time=…` và `n=… | SMO | time=…`; từ n = 30.000 SMO báo `TIMEOUT`.)*

Bài C5 so tốc độ hai thuật toán với linear kernel, số mẫu tăng từ 1.000 đến 100.000. DCD chỉ mất dưới một giây ở mọi kích thước. SMO chậm dần rất nhanh: khoảng 20 đến 30 giây ở 10.000 mẫu, và từ 30.000 mẫu thì vượt giới hạn thời gian. Để video ngắn, demo chỉ chạy một lần và đặt giới hạn 30 giây; báo cáo dùng ba lần chạy và giới hạn 300 giây.

*(Nếu phải chờ lâu, tua nhanh đến khi xuất hiện tiêu đề phần D.)*

## Bước 7 — D · Tách hạt và trích feature

*(Màn hình: `Da tach xong … hat hop le.`, dòng thống kê bỏ qua, rồi `Da trich xuat … hat x 37 dac trung`.)*

Phần D bắt đầu từ ảnh chụp hạt gạo. Script tách từng hạt bằng ngưỡng Otsu và watershed, loại các hạt vỡ, dính nhau hoặc chạm mép ảnh; dòng thống kê cho biết bao nhiêu hạt bị loại vì lý do nào. Sau đó mỗi hạt được trích 37 feature: 7 về hình dạng, 18 về màu sắc và 12 về texture.

## Bước 8 — D · Train và đánh giá

*(Màn hình: năm dòng mô hình `SVM_Linear | Acc: …`, rồi bảng ablation, rồi bảng Platt.)*

Bước cuối huấn luyện trên bộ feature đầy đủ 7.871 hạt. Đánh giá theo phiên chụp: train trên hai phiên, test trên phiên còn lại, để mô hình không học thuộc điều kiện ánh sáng.

*(Khi năm dòng mô hình hiện ra.)* Linear SVM của svmlib tốt nhất, accuracy khoảng 74,6%, nhỉnh hơn Logistic Regression; kernel phi tuyến không giúp thêm.

*(Khi bảng ablation hiện ra.)* Bảng ablation: bỏ bất kỳ nhóm feature nào cũng làm accuracy giảm, nên dùng cả ba nhóm là tốt nhất.

*(Khi bảng Platt hiện ra.)* Bảng cuối dùng xác suất Platt để lọc: chỉ giữ hạt có xác suất từ 0,8 trở lên thì accuracy lên khoảng 89%, mà vẫn giữ được một nửa số hạt.

## Bước 9 — Xem hình

*(Gõ `make figures`. Hai cửa sổ Finder mở ra: `report/figures` và `data/overlays`. Mở lần lượt `C4_heatmap.pdf`, một ảnh `*_overlay.jpg`, `confusion_matrix.png`.)*

Các hình vừa tạo nằm ở đây. Heatmap của C4 cho thấy vùng C và gamma cho error thấp. Ảnh overlay cho thấy kết quả tách hạt: mỗi hạt hợp lệ được viền và đánh số, hạt bị loại được đánh dấu riêng. Cuối cùng là confusion matrix của phần D: Nếp gần như không nhầm, lỗi dồn vào hai cặp giống gần nhau.

Đó là toàn bộ demo. Cảm ơn thầy và các bạn đã theo dõi.

