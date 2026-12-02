---
author:
- Nguyễn Huy Hoàng
- Nguyễn Quốc Kỳ
- |
  Đỗ Hữu Hoài\
  Giảng viên hướng dẫn: TS. Phạm Văn Khánh
bibliography: refs.bib
date: Tháng 12 năm 2026
reference-section-title: Tài liệu tham khảo
title: |
  **Đề tài 4: Máy vector hỗ trợ và phương pháp hàm nhân**\
  Bài tập lớn môn Học máy
---

# 1 Giới thiệu

Trong bài toán phân loại nhị phân, khi hai lớp tách được bằng một siêu
phẳng thì thường có vô số siêu phẳng như vậy. Máy vector hỗ trợ (SVM)
chọn siêu phẳng có *lề* lớn nhất, tức là cách xa nhất các điểm gần nó
của cả hai lớp; phiên bản lề mềm cho phép một số mẫu vi phạm lề với chi
phí điều khiển bởi tham số $C$ (Cortes and Vapnik 1995). Hai tính chất
làm nên sức mạnh của SVM. Thứ nhất, bài toán huấn luyện là quy hoạch
toàn phương lồi, nên mọi cực tiểu địa phương đều là cực tiểu toàn cục và
kết quả không phụ thuộc vào khởi tạo hay thứ tự duyệt mẫu. Thứ hai, bài
toán đối ngẫu chỉ truy cập dữ liệu qua tích vô hướng; thay tích vô hướng
bằng một hàm nhân xác định dương cho phép học biên quyết định phi tuyến
trong một không gian đặc trưng, có thể vô hạn chiều, mà không cần tính
ánh xạ đặc trưng một cách tường minh (Schölkopf and Smola 2002). Nghiệm
cuối cùng chỉ phụ thuộc vào một phần nhỏ các mẫu, gọi là *vector hỗ
trợ*.

Những tính chất này khiến SVM đặc biệt phù hợp với bài toán có *dữ liệu
cỡ nhỏ* (vài trăm đến vài nghìn mẫu) và *đặc trưng thiết kế thủ công*
(vài chục chiều). Đây đúng là bối cảnh của ứng dụng trong báo cáo: phân
loại giống gạo Việt Nam từ đặc trưng hình thái, màu sắc và kết cấu của
từng hạt, với mục đích hỗ trợ kiểm tra tính xác thực của nhãn các giống
gạo đặc sản. Ở quy mô này, các mô hình nhiều tham số thường cần lượng dữ
liệu lớn hơn nhiều so với mức có thể thu thập thủ công. Ngược lại, SVM
chỉ có hai siêu tham số chính ($C$ và tham số của hàm nhân) chọn được
bằng kiểm định chéo, và có các kết quả lý thuyết liên hệ độ thưa của
nghiệm với sai số tổng quát hóa (Mục 2.6).

Mục tiêu của báo cáo là đi trọn từ lý thuyết, qua cài đặt, tới ứng dụng:

- **Lý thuyết** (Mục 2): chứng minh đầy đủ các kết quả nền tảng, gồm
  hình học của lề cực đại, bài toán đối ngẫu và điều kiện KKT của SVM lề
  mềm, sự tương đương với cực tiểu hóa mất mát hinge, định lý biểu diễn
  (Schölkopf et al. 2001), tính chất đóng của hàm nhân xác định dương,
  và cận sai số bỏ-một theo số vector hỗ trợ.

- **Cài đặt** (Mục 3): cài đặt từ đầu thuật toán SMO (Platt 1998) với
  chiến lược chọn cặp vi phạm KKT lớn nhất, hạ tọa độ đối ngẫu cho SVM
  tuyến tính (Hsieh et al. 2008), hồi quy Ridge hàm nhân, mở rộng đa lớp
  và Platt scaling (Platt 1999); đối chiếu kết quả với LIBSVM (Chang and
  Lin 2011).

- **Bài tập và thực nghiệm** (Mục 4): giải tay các ví dụ nhỏ, khảo sát
  ảnh hưởng của $C$ và $\gamma$ bằng kiểm định chéo lồng nhau, kiểm
  chứng thực nghiệm cận sai số bỏ-một, và so sánh thời gian huấn luyện
  của SMO với hạ tọa độ đối ngẫu.

- **Ứng dụng** (Mục 5): thu thập ảnh hạt gạo có kiểm soát, xử lý ảnh,
  trích chọn đặc trưng, so sánh SVM với k-NN và hồi quy logistic, đánh
  giá theo phiên chụp để tránh rò rỉ dữ liệu giữa tập huấn luyện và tập
  kiểm tra.

Mục 6 tóm tắt kết quả và hướng phát triển; Phụ lục A trình bày phân công
công việc. Mã nguồn (thư viện `svmlib/`) và các script tái lập thí
nghiệm (`experiments/`) nằm trong kho mã của nhóm.

## 1.1 Ký hiệu

**Bảng 1:** Ký hiệu dùng trong báo cáo

| Ký hiệu | Ý nghĩa |
|:---|:---|
| $n$, $d$ | số mẫu huấn luyện, số chiều đặc trưng |
| $\boldsymbol{x}_i \in \mathbb{R}^d$, $y_i \in \{-1, +1\}$ | mẫu thứ $i$ và nhãn của nó |
| $\boldsymbol{w}$, $b$ | vector pháp tuyến và hệ số chặn của siêu phẳng |
| $f(\boldsymbol{x}) = \boldsymbol{w}^{\top}\boldsymbol{x}+ b$ | hàm quyết định; dự đoán $\mathop{\mathrm{sign}}f(\boldsymbol{x})$ |
| $\xi_i \ge 0$ | biến bù (slack) của mẫu $i$ trong SVM lề mềm |
| $C > 0$ | tham số phạt của SVM lề mềm |
| $\lambda > 0$ | hệ số chính quy hóa, $C = 1/(\lambda n)$ |
| $\boldsymbol{\alpha}\in \mathbb{R}^n$ | nhân tử Lagrange (biến đối ngẫu) |
| $k(\boldsymbol{x}, \boldsymbol{z})$ | hàm nhân xác định dương |
| $\mathbf{K}$, $K_{ij} = k(\boldsymbol{x}_i, \boldsymbol{x}_j)$ | ma trận Gram |
| $\mathbf{Q}$, $Q_{ij} = y_i y_j K_{ij}$ | ma trận của bài toán đối ngẫu |
| $\mathcal{H}_k$, $\left\lVert \cdot \right\rVert_{\mathcal{H}_k}$ | RKHS sinh bởi $k$ và chuẩn trên đó |
| $\gamma$ | tham số độ rộng của hàm nhân Gauss $\exp(-\gamma\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert^2)$ |
| $\mathcal{S}= \{i : \alpha_i > 0\}$, $n_{\mathrm{SV}}= \left\lvert \mathcal{S} \right\rvert$ | tập và số vector hỗ trợ |
| $I_{\mathrm{up}}$, $I_{\mathrm{low}}$ | tập chỉ số dùng trong điều kiện KKT của SMO |

# 2 Cơ sở lý thuyết

## 2.1 B1. Khoảng cách tới siêu phẳng và bài toán lề cứng

**Mệnh đề 2.1**. *Cho
$\boldsymbol{w}\in \mathbb{R}^d \setminus \{\boldsymbol{0}\}$,
$b \in \mathbb{R}$ và siêu phẳng
$H = \{\boldsymbol{z}\in \mathbb{R}^d : \boldsymbol{w}^{\top}\boldsymbol{z}+ b = 0\}$.
Với mọi $\boldsymbol{x}\in \mathbb{R}^d$,
$$\operatorname{dist}(\boldsymbol{x}, H) \coloneqq \min_{\boldsymbol{z}\in H} \left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert
  = \frac{\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert}{\left\lVert \boldsymbol{w} \right\rVert}.$$*

*Proof.* Ta chứng minh hai chiều: mọi điểm của $H$ cách $\boldsymbol{x}$
ít nhất một lượng
$\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert/\left\lVert \boldsymbol{w} \right\rVert$,
và có một điểm của $H$ đạt đúng khoảng cách đó.

*Cận dưới.* Lấy $\boldsymbol{z}\in H$ bất kỳ. Vì
$\boldsymbol{w}^{\top}\boldsymbol{z}+ b = 0$ nên
$$\boldsymbol{w}^{\top}\boldsymbol{x}+ b = (\boldsymbol{w}^{\top}\boldsymbol{x}+ b) - (\boldsymbol{w}^{\top}\boldsymbol{z}+ b) = \boldsymbol{w}^{\top}(\boldsymbol{x}- \boldsymbol{z}).$$
Áp dụng bất đẳng thức Cauchy--Schwarz cho hai vector $\boldsymbol{w}$ và
$\boldsymbol{x}- \boldsymbol{z}$:
$$\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert = \left\lvert \boldsymbol{w}^{\top}(\boldsymbol{x}- \boldsymbol{z}) \right\rvert \le \left\lVert \boldsymbol{w} \right\rVert\,\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert.$$
Vì $\boldsymbol{w}\ne \boldsymbol{0}$ nên
$\left\lVert \boldsymbol{w} \right\rVert > 0$, chia hai vế cho
$\left\lVert \boldsymbol{w} \right\rVert$ ta được
$\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert \ge \left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert/\left\lVert \boldsymbol{w} \right\rVert$
với mọi $\boldsymbol{z}\in H$.

*Dấu bằng đạt được.* Đặt
$t = (\boldsymbol{w}^{\top}\boldsymbol{x}+ b)/\left\lVert \boldsymbol{w} \right\rVert^2$
và $\boldsymbol{z}^\star = \boldsymbol{x}- t\boldsymbol{w}$, tức là đi
từ $\boldsymbol{x}$ dọc theo pháp tuyến $\boldsymbol{w}$. Khi đó
$$\boldsymbol{w}^{\top}\boldsymbol{z}^\star + b = \boldsymbol{w}^{\top}\boldsymbol{x}+ b - t\,\boldsymbol{w}^{\top}\boldsymbol{w}
  = (\boldsymbol{w}^{\top}\boldsymbol{x}+ b) - \frac{\boldsymbol{w}^{\top}\boldsymbol{x}+ b}{\left\lVert \boldsymbol{w} \right\rVert^2}\,\left\lVert \boldsymbol{w} \right\rVert^2 = 0,$$
nên $\boldsymbol{z}^\star \in H$, và
$$\left\lVert \boldsymbol{x}- \boldsymbol{z}^\star \right\rVert = \left\lVert t\boldsymbol{w} \right\rVert = \left\lvert t \right\rvert\,\left\lVert \boldsymbol{w} \right\rVert
  = \frac{\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert}{\left\lVert \boldsymbol{w} \right\rVert^2}\,\left\lVert \boldsymbol{w} \right\rVert = \frac{\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert}{\left\lVert \boldsymbol{w} \right\rVert}.$$
Hai phần trên cho thấy giá trị nhỏ nhất tồn tại, đạt tại
$\boldsymbol{z}^\star$, và bằng
$\left\lvert \boldsymbol{w}^{\top}\boldsymbol{x}+ b \right\rvert/\left\lVert \boldsymbol{w} \right\rVert$. ◻

**Nhận xét 2.2**. Đại lượng có dấu
$(\boldsymbol{w}^{\top}\boldsymbol{x}+ b)/\left\lVert \boldsymbol{w} \right\rVert$
dương khi $\boldsymbol{x}$ nằm về phía mà $\boldsymbol{w}$ chỉ tới, âm ở
phía ngược lại. Vì vậy với nhãn $y_i \in \{-1, +1\}$, số
$y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b)/\left\lVert \boldsymbol{w} \right\rVert$
bằng khoảng cách từ $\boldsymbol{x}_i$ tới $H$ nếu $\boldsymbol{x}_i$
được phân loại đúng, và mang dấu âm nếu bị phân loại sai. Đây là *lề
hình học* của mẫu $i$.

**Mệnh đề 2.3**. *Giả sử dữ liệu $\{(\boldsymbol{x}_i, y_i)\}_{i=1}^n$
khả tách tuyến tính và mỗi lớp có ít nhất một mẫu. Bài toán cực đại lề
hình học $$
\tag{1}
  \max_{\boldsymbol{w}\ne \boldsymbol{0},\, b} \; \min_{1 \le i \le n} \frac{y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b)}{\left\lVert \boldsymbol{w} \right\rVert}
$$ tương đương với bài toán $$
\tag{2}
  \min_{\boldsymbol{w}, b} \; \frac{1}{2}\left\lVert \boldsymbol{w} \right\rVert^2
  \quad \text{với ràng buộc} \quad y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b) \ge 1, \; i = 1, \dots, n,
$$ theo nghĩa: siêu phẳng tối ưu của hai bài toán trùng nhau, và lề cực
đại bằng $1/\left\lVert \boldsymbol{w}^\star \right\rVert$.*

*Proof.* Với $\boldsymbol{w}\ne \boldsymbol{0}$, ký hiệu lề hình học
$\gamma(\boldsymbol{w}, b) = \min_i y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b)/\left\lVert \boldsymbol{w} \right\rVert$
và tập ràng buộc của (2)
$$F = \{(\boldsymbol{w}, b) : y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b) \ge 1, \; i = 1, \dots, n\}.$$
Chọn một chỉ số $p$ có $y_p = +1$ và một chỉ số $q$ có $y_q = -1$.

*Bước 1 (tính chất của $F$).* (a) $F \ne \emptyset$: vì dữ liệu khả tách
nên có $(\tilde\boldsymbol{w}, \tilde b)$ với
$\tilde s = \min_i y_i(\tilde\boldsymbol{w}^{\top}\boldsymbol{x}_i + \tilde b) > 0$;
khi đó $(\tilde\boldsymbol{w}/\tilde s, \tilde b/\tilde s) \in F$. (b)
Mọi $(\boldsymbol{w}, b) \in F$ đều có
$\boldsymbol{w}\ne \boldsymbol{0}$: nếu $\boldsymbol{w}= \boldsymbol{0}$
thì ràng buộc của $p$ và $q$ cho $b \ge 1$ và $-b \ge 1$, mâu thuẫn. (c)
$F$ là giao của $n$ nửa không gian đóng nên là tập lồi, đóng.

*Bước 2 (bất biến tỉ lệ).* Với mọi $c > 0$,
$$\gamma(c\boldsymbol{w}, cb) = \min_i \frac{c\, y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b)}{c\left\lVert \boldsymbol{w} \right\rVert} = \gamma(\boldsymbol{w}, b).$$
Điều kiện $c > 0$ là cần thiết: với $c < 0$ mọi dấu $y_i(\cdot)$ bị đảo.
Hệ quả: nếu $\gamma(\boldsymbol{w}, b) > 0$, đặt
$s = \min_i y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b) > 0$ thì
$(\bar\boldsymbol{w}, \bar b) = (\boldsymbol{w}/s, b/s) \in F$,
$\min_i y_i(\bar\boldsymbol{w}^{\top}\boldsymbol{x}_i + \bar b) = 1$ và
$\gamma(\boldsymbol{w}, b) = \gamma(\bar\boldsymbol{w}, \bar b) = 1/\left\lVert \bar\boldsymbol{w} \right\rVert$.

*Bước 3 ((2) có nghiệm).* Lấy $(\boldsymbol{w}_0, b_0) \in F$ và
$R = \left\lVert \boldsymbol{w}_0 \right\rVert$. Với
$(\boldsymbol{w}, b) \in F$ thỏa
$\left\lVert \boldsymbol{w} \right\rVert \le R$, ràng buộc của $p$ và
$q$ cùng Cauchy--Schwarz cho
$$1 - R\left\lVert \boldsymbol{x}_p \right\rVert \;\le\; 1 - \boldsymbol{w}^{\top}\boldsymbol{x}_p \;\le\; b \;\le\; -1 - \boldsymbol{w}^{\top}\boldsymbol{x}_q \;\le\; -1 + R\left\lVert \boldsymbol{x}_q \right\rVert.$$
Vậy
$S = \{(\boldsymbol{w}, b) \in F : \left\lVert \boldsymbol{w} \right\rVert \le R\}$
đóng, bị chặn, khác rỗng, tức là compact, nên hàm liên tục
$\frac12\left\lVert \boldsymbol{w} \right\rVert^2$ đạt giá trị nhỏ nhất
trên $S$ (định lý Weierstrass). Mọi điểm của $F \setminus S$ có
$\frac12\left\lVert \boldsymbol{w} \right\rVert^2 > \frac12 R^2 \ge \frac12\left\lVert \boldsymbol{w}_0 \right\rVert^2$,
nên điểm cực tiểu trên $S$ cũng là nghiệm của (2).

*Bước 4 (tại nghiệm, có ràng buộc chặt).* Gọi
$(\boldsymbol{w}^\star, b^\star)$ là một nghiệm của (2) và
$s^\star = \min_i y_i(\boldsymbol{w}^{\star\top}\boldsymbol{x}_i + b^\star) \ge 1$.
Giả sử $s^\star > 1$. Khi đó
$(\boldsymbol{w}^\star/s^\star, b^\star/s^\star) \in F$ và, vì
$\boldsymbol{w}^\star \ne \boldsymbol{0}$,
$$\tfrac12\left\lVert \boldsymbol{w}^\star/s^\star \right\rVert^2 = \tfrac{1}{(s^\star)^2}\cdot\tfrac12\left\lVert \boldsymbol{w}^\star \right\rVert^2
  < \tfrac12\left\lVert \boldsymbol{w}^\star \right\rVert^2,$$ mâu thuẫn
với tính tối ưu. Vậy $s^\star = 1$ và
$\gamma(\boldsymbol{w}^\star, b^\star) = 1/\left\lVert \boldsymbol{w}^\star \right\rVert$.

*Bước 5 (nghiệm của (2) cực đại lề).* Lấy
$\boldsymbol{w}\ne \boldsymbol{0}$, $b$ bất kỳ. Nếu
$\gamma(\boldsymbol{w}, b) \le 0$ thì hiển nhiên
$\gamma(\boldsymbol{w}, b) < \gamma(\boldsymbol{w}^\star, b^\star)$. Nếu
$\gamma(\boldsymbol{w}, b) > 0$, theo Bước 2 có
$(\bar\boldsymbol{w}, \bar b) \in F$ với
$\gamma(\boldsymbol{w}, b) = 1/\left\lVert \bar\boldsymbol{w} \right\rVert$.
Do $(\boldsymbol{w}^\star, b^\star)$ tối ưu trên $F$ nên
$\left\lVert \bar\boldsymbol{w} \right\rVert \ge \left\lVert \boldsymbol{w}^\star \right\rVert$,
suy ra
$\gamma(\boldsymbol{w}, b) \le 1/\left\lVert \boldsymbol{w}^\star \right\rVert = \gamma(\boldsymbol{w}^\star, b^\star)$.
Vậy giá trị lớn nhất của (1) bằng
$1/\left\lVert \boldsymbol{w}^\star \right\rVert$ và đạt tại
$(\boldsymbol{w}^\star, b^\star)$.

*Bước 6 (nghiệm duy nhất, cùng một siêu phẳng).* (a)
$\boldsymbol{w}^\star$ duy nhất: nếu $(\boldsymbol{w}_1, b_1)$,
$(\boldsymbol{w}_2, b_2)$ cùng tối ưu với giá trị $p^\star$ thì trung
điểm của chúng thuộc $F$ (Bước 1c) và theo đẳng thức hình bình hành
$$\tfrac12\left\lVert \tfrac{\boldsymbol{w}_1 + \boldsymbol{w}_2}{2} \right\rVert^2
  = \tfrac14\left\lVert \boldsymbol{w}_1 \right\rVert^2 + \tfrac14\left\lVert \boldsymbol{w}_2 \right\rVert^2 - \tfrac18\left\lVert \boldsymbol{w}_1 - \boldsymbol{w}_2 \right\rVert^2
  = p^\star - \tfrac18\left\lVert \boldsymbol{w}_1 - \boldsymbol{w}_2 \right\rVert^2,$$
nhỏ hơn $p^\star$ nếu $\boldsymbol{w}_1 \ne \boldsymbol{w}_2$, mâu
thuẫn. (b) $b^\star$ duy nhất: nếu $(\boldsymbol{w}^\star, b_1)$ và
$(\boldsymbol{w}^\star, b_2)$ cùng tối ưu với $b_1 < b_2$ thì
$(\boldsymbol{w}^\star, \bar b)$, $\bar b = \frac{b_1 + b_2}{2}$, cũng
tối ưu. Với $y_i = +1$:
$\boldsymbol{w}^{\star\top}\boldsymbol{x}_i + \bar b > \boldsymbol{w}^{\star\top}\boldsymbol{x}_i + b_1 \ge 1$;
với $y_i = -1$:
$-(\boldsymbol{w}^{\star\top}\boldsymbol{x}_i + \bar b) > -(\boldsymbol{w}^{\star\top}\boldsymbol{x}_i + b_2) \ge 1$.
Như vậy mọi ràng buộc đều ngặt tại một nghiệm, trái với Bước 4. (c) Nếu
$(\boldsymbol{w}, b)$ là một nghiệm của (1) thì
$\gamma(\boldsymbol{w}, b) = 1/\left\lVert \boldsymbol{w}^\star \right\rVert > 0$;
điểm chuẩn hóa $(\bar\boldsymbol{w}, \bar b) \in F$ của nó có
$\left\lVert \bar\boldsymbol{w} \right\rVert = 1/\gamma(\boldsymbol{w}, b) = \left\lVert \boldsymbol{w}^\star \right\rVert$,
nên cũng là nghiệm của (2), do đó
$(\bar\boldsymbol{w}, \bar b) = (\boldsymbol{w}^\star, b^\star)$. Tức là
$(\boldsymbol{w}, b) = s\,(\boldsymbol{w}^\star, b^\star)$ với $s > 0$,
mô tả cùng một siêu phẳng. ◻

**Nhận xét 2.4**. Bài toán (1) có vô số nghiệm (cả tia
$\{c(\boldsymbol{w}^\star, b^\star) : c > 0\}$), không lồi và không khả
vi. Việc cố định lề hàm
$\min_i y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b) = 1$ chọn ra đúng
một đại diện trên tia đó và biến bài toán thành quy hoạch toàn phương
lồi (2). Hệ số $\frac12$ và việc dùng
$\left\lVert \boldsymbol{w} \right\rVert^2$ thay cho
$\left\lVert \boldsymbol{w} \right\rVert$ chỉ để hàm mục tiêu khả vi và
có đạo hàm gọn; chúng không làm thay đổi nghiệm vì
$t \mapsto \frac12 t^2$ tăng trên $[0, \infty)$.

## 2.2 B2. Bài toán đối ngẫu của SVM lề mềm và điều kiện KKT

Với ánh xạ đặc trưng $\phi$ thỏa
$k(\boldsymbol{x}, \boldsymbol{z}) = \left\langle \phi(\boldsymbol{x}), \phi(\boldsymbol{z}) \right\rangle$,
bài toán gốc của SVM lề mềm là $$
\tag{3}
  \min_{\boldsymbol{w}, b, \boldsymbol{\xi}} \; \frac{1}{2}\left\lVert \boldsymbol{w} \right\rVert^2 + C\sum_{i=1}^n \xi_i
  \quad \text{với ràng buộc} \quad
  y_i\bigl(\boldsymbol{w}^{\top}\phi(\boldsymbol{x}_i) + b\bigr) \ge 1 - \xi_i, \;\; \xi_i \ge 0.
$$

**Định lý 2.5**. *Bài toán đối ngẫu của (3) là $$
\tag{4}
\begin{aligned}
  \max_{\boldsymbol{\alpha}} \; D(\boldsymbol{\alpha}) &= \sum_{i=1}^n \alpha_i
  - \frac{1}{2}\sum_{i,j=1}^n \alpha_i\alpha_j y_i y_j k(\boldsymbol{x}_i, \boldsymbol{x}_j) \\
  \text{với ràng buộc} \quad & 0 \le \alpha_i \le C, \;\; \sum_{i=1}^n \alpha_i y_i = 0,
\end{aligned}
$$ và tại nghiệm
$\boldsymbol{w}^\star = \sum_i \alpha_i^\star y_i \phi(\boldsymbol{x}_i)$,
tức
$f(\boldsymbol{x}) = \sum_i \alpha_i^\star y_i k(\boldsymbol{x}_i, \boldsymbol{x}) + b^\star$.
Hơn nữa, với mọi $i$:
$$\alpha_i^\star = 0 \Rightarrow y_i f(\boldsymbol{x}_i) \ge 1, \qquad
  0 < \alpha_i^\star < C \Rightarrow y_i f(\boldsymbol{x}_i) = 1, \qquad
  \alpha_i^\star = C \Rightarrow y_i f(\boldsymbol{x}_i) \le 1.$$*

*Proof.* Để gọn, viết $\phi_i = \phi(\boldsymbol{x}_i)$ và giả sử $\phi$
nhận giá trị trong một không gian Hilbert (chẳng hạn $\mathbb{R}^D$).
Bài toán (3) có hàm mục tiêu lồi và mọi ràng buộc đều affine theo
$(\boldsymbol{w}, b, \boldsymbol{\xi})$.

*Bước 1 (Lagrangian).* Gán nhân tử $\alpha_i \ge 0$ cho ràng buộc
$y_i(\boldsymbol{w}^{\top}\phi_i + b) \ge 1 - \xi_i$ và $\mu_i \ge 0$
cho ràng buộc $\xi_i \ge 0$:
$$L(\boldsymbol{w}, b, \boldsymbol{\xi}, \boldsymbol{\alpha}, \boldsymbol{\mu}) = \frac12\left\lVert \boldsymbol{w} \right\rVert^2 + C\sum_i \xi_i
  - \sum_i \alpha_i\bigl[y_i(\boldsymbol{w}^{\top}\phi_i + b) - 1 + \xi_i\bigr] - \sum_i \mu_i\xi_i .$$
Gom các số hạng theo từng biến:
$$L = \Bigl(\frac12\left\lVert \boldsymbol{w} \right\rVert^2 - \boldsymbol{w}^{\top}\boldsymbol{u}\Bigr) - b\sum_i \alpha_i y_i
  + \sum_i \xi_i (C - \alpha_i - \mu_i) + \sum_i \alpha_i,
  \qquad \boldsymbol{u}\coloneqq \sum_i \alpha_i y_i \phi_i .$$

*Bước 2 (hàm đối ngẫu).* Hàm đối ngẫu là
$g(\boldsymbol{\alpha}, \boldsymbol{\mu}) = \inf_{\boldsymbol{w}, b, \boldsymbol{\xi}} L$.

- Theo $b$: $L$ tuyến tính theo $b$, nên $\inf_b L = -\infty$ trừ khi
  $\sum_i \alpha_i y_i = 0$.

- Theo $\xi_i$: tương tự, $\inf_{\xi_i} L = -\infty$ trừ khi
  $C - \alpha_i - \mu_i = 0$.

- Theo $\boldsymbol{w}$: hoàn thành bình phương,
  $\frac12\left\lVert \boldsymbol{w} \right\rVert^2 - \boldsymbol{w}^{\top}\boldsymbol{u}= \frac12\left\lVert \boldsymbol{w}- \boldsymbol{u} \right\rVert^2 - \frac12\left\lVert \boldsymbol{u} \right\rVert^2$,
  nhỏ nhất tại $\boldsymbol{w}= \boldsymbol{u}$ với giá trị
  $-\frac12\left\lVert \boldsymbol{u} \right\rVert^2$.

Vậy khi $\sum_i \alpha_i y_i = 0$ và $\mu_i = C - \alpha_i$,
$$g(\boldsymbol{\alpha}, \boldsymbol{\mu}) = \sum_i \alpha_i - \frac12\Bigl\lVert \sum_i \alpha_i y_i \phi_i \Bigr\rVert^2
  = \sum_i \alpha_i - \frac12\sum_{i,j} \alpha_i \alpha_j y_i y_j k(\boldsymbol{x}_i, \boldsymbol{x}_j) = D(\boldsymbol{\alpha}),$$
và $g = -\infty$ trong mọi trường hợp khác. Điều kiện
$\mu_i = C - \alpha_i \ge 0$ cùng $\alpha_i \ge 0$ tương đương
$0 \le \alpha_i \le C$. Cực đại $g$ chính là bài toán (4).

*Bước 3 (đối ngẫu mạnh và KKT).* Bài toán gốc lồi, ràng buộc affine và
khả thi (ví dụ $\boldsymbol{w}= \boldsymbol{0}$, $b = 0$, $\xi_i = 1$),
nên theo điều kiện Slater dạng ràng buộc affine (Boyd and Vandenberghe
2004, Mục 5.2.3), đối ngẫu mạnh xảy ra: giá trị tối ưu của hai bài toán
bằng nhau. Khi đó
$(\boldsymbol{w}^\star, b^\star, \boldsymbol{\xi}^\star)$ và
$(\boldsymbol{\alpha}^\star, \boldsymbol{\mu}^\star)$ lần lượt là nghiệm
của bài toán gốc và đối ngẫu khi và chỉ khi chúng thỏa các điều kiện KKT
(Boyd and Vandenberghe 2004, Mục 5.5.3):

1.  khả thi gốc: $y_i f(\boldsymbol{x}_i) \ge 1 - \xi_i^\star$ và
    $\xi_i^\star \ge 0$, với
    $f(\boldsymbol{x}) = \boldsymbol{w}^{\star\top}\phi(\boldsymbol{x}) + b^\star$;

2.  khả thi đối ngẫu: $\alpha_i^\star \ge 0$, $\mu_i^\star \ge 0$;

3.  điều kiện dừng:
    $\boldsymbol{w}^\star = \sum_i \alpha_i^\star y_i \phi_i$,
    $\sum_i \alpha_i^\star y_i = 0$, $\alpha_i^\star + \mu_i^\star = C$;

4.  bù lệch:
    $\alpha_i^\star\bigl[y_i f(\boldsymbol{x}_i) - 1 + \xi_i^\star\bigr] = 0$
    và $\mu_i^\star \xi_i^\star = 0$.

Từ điều kiện dừng,
$f(\boldsymbol{x}) = \sum_i \alpha_i^\star y_i \phi_i^{\top}\phi(\boldsymbol{x}) + b^\star = \sum_i \alpha_i^\star y_i k(\boldsymbol{x}_i, \boldsymbol{x}) + b^\star$.

*Bước 4 (ba trường hợp).*

- $\alpha_i^\star = 0$: khi đó $\mu_i^\star = C > 0$, bù lệch cho
  $\xi_i^\star = 0$, và khả thi gốc cho $y_i f(\boldsymbol{x}_i) \ge 1$.

- $0 < \alpha_i^\star < C$: khi đó
  $\mu_i^\star = C - \alpha_i^\star > 0$ nên $\xi_i^\star = 0$; vì
  $\alpha_i^\star > 0$, bù lệch cho
  $y_i f(\boldsymbol{x}_i) = 1 - \xi_i^\star = 1$.

- $\alpha_i^\star = C$: vì $\alpha_i^\star > 0$, bù lệch cho
  $y_i f(\boldsymbol{x}_i) = 1 - \xi_i^\star \le 1$ do
  $\xi_i^\star \ge 0$.

 ◻

**Nhận xét 2.6**. Chiều ngược lại cũng suy ra được từ KKT: nếu
$y_i f(\boldsymbol{x}_i) > 1$ thì
$y_i f(\boldsymbol{x}_i) - 1 + \xi_i^\star > 0$ nên
$\alpha_i^\star = 0$; nếu $y_i f(\boldsymbol{x}_i) < 1$ thì
$\xi_i^\star \ge 1 - y_i f(\boldsymbol{x}_i) > 0$ nên $\mu_i^\star = 0$,
tức $\alpha_i^\star = C$. Như vậy mẫu nằm ngoài lề không ảnh hưởng tới
nghiệm; chỉ các *vector hỗ trợ* ($\alpha_i^\star > 0$) xuất hiện trong
$f$. Hệ số chặn được tính từ một vector hỗ trợ tự do bất kỳ
($0 < \alpha_i^\star < C$):
$b^\star = y_i - \sum_j \alpha_j^\star y_j k(\boldsymbol{x}_j, \boldsymbol{x}_i)$.

## 2.3 B3. Dạng hàm mất mát hinge

**Mệnh đề 2.7**. *Với $\lambda = 1/(Cn)$,
$(\boldsymbol{w}^\star, b^\star)$ là nghiệm của (3) khi và chỉ khi nó là
nghiệm của $$
\tag{5}
  \min_{\boldsymbol{w}, b} \; \frac{\lambda}{2}\left\lVert \boldsymbol{w} \right\rVert^2
  + \frac{1}{n}\sum_{i=1}^n \max\{0,\, 1 - y_i f(\boldsymbol{x}_i)\}.
$$ Ngoài ra, hàm $t \mapsto \max\{0,\, 1 - t\}$ lồi và
$\max\{0,\, 1 - t\} \ge \mathbf{1}\!\left[t \le 0\right]$ với mọi
$t \in \mathbb{R}$.*

*Proof.* Ký hiệu $h(t) = \max\{0,\, 1 - t\}$ và
$f(\boldsymbol{x}) = \boldsymbol{w}^{\top}\phi(\boldsymbol{x}) + b$.

*Bước 1 (khử biến bù).* Cố định $(\boldsymbol{w}, b)$. Hai ràng buộc của
$\xi_i$ trong (3) là $\xi_i \ge 1 - y_i f(\boldsymbol{x}_i)$ và
$\xi_i \ge 0$, tương đương $\xi_i \ge h(y_i f(\boldsymbol{x}_i))$. Hàm
mục tiêu tăng ngặt theo mỗi $\xi_i$ (vì $C > 0$), nên với
$(\boldsymbol{w}, b)$ cố định, $\boldsymbol{\xi}$ tốt nhất là
$\xi_i = h(y_i f(\boldsymbol{x}_i))$. Do đó
$(\boldsymbol{w}^\star, b^\star, \boldsymbol{\xi}^\star)$ là nghiệm của
(3) khi và chỉ khi $\xi_i^\star = h(y_i f^\star(\boldsymbol{x}_i))$ và
$(\boldsymbol{w}^\star, b^\star)$ cực tiểu hóa
$$P(\boldsymbol{w}, b) = \frac12\left\lVert \boldsymbol{w} \right\rVert^2 + C\sum_{i=1}^n h\bigl(y_i f(\boldsymbol{x}_i)\bigr).$$

*Bước 2 (đổi tỉ lệ).* Với $\lambda = 1/(Cn)$,
$$P(\boldsymbol{w}, b) = Cn\Bigl[\frac{1}{Cn}\cdot\frac12\left\lVert \boldsymbol{w} \right\rVert^2 + \frac1n\sum_{i=1}^n h\bigl(y_i f(\boldsymbol{x}_i)\bigr)\Bigr]
  = Cn \cdot J_\lambda(\boldsymbol{w}, b),$$ trong đó $J_\lambda$ là hàm
mục tiêu của (5). Nhân với hằng số dương $Cn$ không đổi tập nghiệm, nên
$P$ và $J_\lambda$ có cùng nghiệm.

*Bước 3 (tính lồi).* $h(t) = \max\{\ell_1(t), \ell_2(t)\}$ với
$\ell_1(t) = 0$, $\ell_2(t) = 1 - t$ là các hàm affine. Với
$t, s \in \mathbb{R}$ và $\theta \in [0, 1]$, mỗi $\ell_k$ thỏa
$\ell_k(\theta t + (1-\theta)s) = \theta\ell_k(t) + (1-\theta)\ell_k(s) \le \theta h(t) + (1-\theta)h(s)$;
lấy max theo $k$ ta được
$h(\theta t + (1-\theta)s) \le \theta h(t) + (1-\theta)h(s)$.

*Bước 4 (cận trên của mất mát 0--1).* Nếu $t \le 0$ thì
$h(t) \ge 1 - t \ge 1 = \mathbf{1}\!\left[t \le 0\right]$. Nếu $t > 0$
thì $h(t) \ge 0 = \mathbf{1}\!\left[t \le 0\right]$. ◻

**Nhận xét 2.8**. Vì $y_i f(\boldsymbol{x}_i)$ là hàm affine của
$(\boldsymbol{w}, b)$ và $h$ lồi, $J_\lambda$ là tổng của một hàm lồi
ngặt theo $\boldsymbol{w}$ và các hàm lồi, nên (5) là bài toán lồi. Bước
4 cho
$\frac1n\sum_i \mathbf{1}\!\left[y_i f(\boldsymbol{x}_i) \le 0\right] \le \frac1n\sum_i h(y_i f(\boldsymbol{x}_i))$:
sai số huấn luyện bị chặn trên bởi rủi ro hinge. Thay vì cực tiểu mất
mát 0--1 (không lồi, NP-khó), SVM cực tiểu một cận trên lồi của nó cộng
với số hạng chính quy hóa
$\frac\lambda2\left\lVert \boldsymbol{w} \right\rVert^2$. Quan hệ
$C = 1/(\lambda n)$ cho thấy $C$ lớn tương ứng với chính quy hóa yếu.

## 2.4 B4. Định lý biểu diễn

**Định lý 2.9** (Schölkopf et al. (2001)). *Cho $k$ là hàm nhân xác định
dương trên $\mathcal{X}$ với RKHS $\mathcal{H}_k$, dữ liệu
$(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_n, y_n)$, hàm mất mát
bất kỳ
$c : (\mathcal{X}\times \mathbb{R}\times \mathbb{R})^n \to \mathbb{R}\cup \{\infty\}$
và $\Omega : [0, \infty) \to \mathbb{R}$ tăng nghiêm ngặt. Xét bài toán
$$
\tag{6}
  \min_{f \in \mathcal{H}_k} \; R(f) \coloneqq c\bigl((\boldsymbol{x}_1, y_1, f(\boldsymbol{x}_1)), \dots, (\boldsymbol{x}_n, y_n, f(\boldsymbol{x}_n))\bigr)
  + \Omega\bigl(\left\lVert f \right\rVert_{\mathcal{H}_k}\bigr)
$$ và giả sử giá trị nhỏ nhất của nó hữu hạn. Khi đó mọi nghiệm
$f^\star$ của (6) đều có dạng
$f^\star = \sum_{i=1}^n \alpha_i k(\boldsymbol{x}_i, \cdot)$ với
$\alpha_i \in \mathbb{R}$.*

*Proof.* Nhắc lại hai tính chất định nghĩa RKHS (Aronszajn 1950): với
mọi $\boldsymbol{x}\in \mathcal{X}$, hàm $k(\boldsymbol{x}, \cdot)$
thuộc $\mathcal{H}_k$, và với mọi $f \in \mathcal{H}_k$ có *tính chất
tái sinh*
$f(\boldsymbol{x}) = \left\langle f, k(\boldsymbol{x}, \cdot) \right\rangle_{\mathcal{H}_k}$.

*Bước 1 (phân tích trực giao).* Đặt
$V = \mathop{\mathrm{span}}\{k(\boldsymbol{x}_1, \cdot), \dots, k(\boldsymbol{x}_n, \cdot)\}$.
$V$ hữu hạn chiều nên là không gian con đóng của $\mathcal{H}_k$, và
theo định lý chiếu trực giao mọi $f \in \mathcal{H}_k$ viết được duy
nhất dưới dạng $f = f_\parallel + f_\perp$ với $f_\parallel \in V$ và
$f_\perp \perp V$.

*Bước 2 (giá trị tại dữ liệu chỉ phụ thuộc $f_\parallel$).* Với mỗi $j$,
hàm $k(\boldsymbol{x}_j, \cdot)$ thuộc $V$ còn $f_\perp$ trực giao với
$V$, do đó
$$f(\boldsymbol{x}_j) = \left\langle f_\parallel + f_\perp, k(\boldsymbol{x}_j, \cdot) \right\rangle_{\mathcal{H}_k}
  = \left\langle f_\parallel, k(\boldsymbol{x}_j, \cdot) \right\rangle_{\mathcal{H}_k} + \underbrace{\left\langle f_\perp, k(\boldsymbol{x}_j, \cdot) \right\rangle_{\mathcal{H}_k}}_{=\,0}
  = f_\parallel(\boldsymbol{x}_j).$$ Vậy số hạng mất mát $c(\cdots)$ của
$f$ và của $f_\parallel$ bằng nhau.

*Bước 3 (chuẩn).* Theo định lý Pythagoras,
$\left\lVert f \right\rVert_{\mathcal{H}_k}^2 = \left\lVert f_\parallel \right\rVert_{\mathcal{H}_k}^2 + \left\lVert f_\perp \right\rVert_{\mathcal{H}_k}^2 \ge \left\lVert f_\parallel \right\rVert_{\mathcal{H}_k}^2$,
dấu bằng khi và chỉ khi $f_\perp = 0$.

*Bước 4 (kết luận).* Giả sử $f^\star$ là một nghiệm nhưng
$f^\star_\perp \ne 0$. Khi đó
$\left\lVert f^\star_\parallel \right\rVert_{\mathcal{H}_k} < \left\lVert f^\star \right\rVert_{\mathcal{H}_k}$
và vì $\Omega$ tăng nghiêm ngặt,
$\Omega(\left\lVert f^\star_\parallel \right\rVert_{\mathcal{H}_k}) < \Omega(\left\lVert f^\star \right\rVert_{\mathcal{H}_k})$.
Kết hợp Bước 2 và giá trị $R(f^\star)$ hữu hạn, ta được
$R(f^\star_\parallel) < R(f^\star)$, mâu thuẫn. Vậy
$f^\star = f^\star_\parallel \in V$, tức
$f^\star = \sum_i \alpha_i k(\boldsymbol{x}_i, \cdot)$. ◻

**Nhận xét 2.10**. SVM lề mềm là trường hợp riêng với
$\Omega(t) = \frac12 t^2$ và
$c = C\sum_i \max\{0,\, 1 - y_i(f(\boldsymbol{x}_i) + b)\}$. Hệ số chặn
$b$ không bị chính quy hóa; phiên bản *bán tham số* của định lý
(Schölkopf et al. 2001) cho nghiệm dạng $f^\star + b$ với
$f^\star \in V$. Đây là lý do nghiệm SVM chỉ cần $n$ hệ số $\alpha_i$ và
chỉ truy cập dữ liệu qua $k(\boldsymbol{x}_i, \boldsymbol{x}_j)$, dù
$\mathcal{H}_k$ có thể vô hạn chiều (như với hàm nhân Gauss). Nếu
$\Omega$ chỉ không giảm thì lập luận trên vẫn cho thấy *có ít nhất một*
nghiệm dạng này (thay $f^\star$ bởi $f^\star_\parallel$), nhưng không
phải mọi nghiệm.

## 2.5 B5. Tính chất đóng của hàm nhân xác định dương

**Định nghĩa 2.11**. Hàm đối xứng
$k : \mathcal{X}\times \mathcal{X}\to \mathbb{R}$ được gọi là *xác định
dương* nếu với mọi $m \in \mathbb{N}$, mọi
$\boldsymbol{x}_1, \dots, \boldsymbol{x}_m \in \mathcal{X}$ và mọi
$\boldsymbol{c}\in \mathbb{R}^m$:
$\sum_{i,j=1}^m c_i c_j k(\boldsymbol{x}_i, \boldsymbol{x}_j) \ge 0$,
tức là mọi ma trận Gram đều nửa xác định dương.

**Bổ đề 2.12** (Định lý tích Schur). *Nếu
$\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times m}$ nửa xác định dương
thì tích Hadamard $\mathbf{A} \circ \mathbf{B}$ cũng nửa xác định
dương.*

*Proof.* Vì $\mathbf{A}$, $\mathbf{B}$ đối xứng nửa xác định dương, theo
định lý phổ
$\mathbf{A} = \sum_k \lambda_k \boldsymbol{u}_k\boldsymbol{u}_k^{\top}$
và $\mathbf{B} = \sum_l \mu_l \boldsymbol{v}_l\boldsymbol{v}_l^{\top}$
với $\lambda_k, \mu_l \ge 0$. Phần tử $(i, j)$ của
$(\boldsymbol{u}\boldsymbol{u}^{\top}) \circ (\boldsymbol{v}\boldsymbol{v}^{\top})$
là
$u_i u_j v_i v_j = (\boldsymbol{u}\circ \boldsymbol{v})_i (\boldsymbol{u}\circ \boldsymbol{v})_j$,
nên
$(\boldsymbol{u}\boldsymbol{u}^{\top}) \circ (\boldsymbol{v}\boldsymbol{v}^{\top}) = (\boldsymbol{u}\circ \boldsymbol{v})(\boldsymbol{u}\circ \boldsymbol{v})^{\top}$.
Tích Hadamard tuyến tính theo từng thừa số, do đó với mọi
$\boldsymbol{c}\in \mathbb{R}^m$,
$$\boldsymbol{c}^{\top}(\mathbf{A} \circ \mathbf{B})\boldsymbol{c}
  = \sum_{k,l} \lambda_k \mu_l\, \boldsymbol{c}^{\top}(\boldsymbol{u}_k \circ \boldsymbol{v}_l)(\boldsymbol{u}_k \circ \boldsymbol{v}_l)^{\top}\boldsymbol{c}
  = \sum_{k,l} \lambda_k \mu_l \bigl((\boldsymbol{u}_k \circ \boldsymbol{v}_l)^{\top}\boldsymbol{c}\bigr)^2 \ge 0.$$
Hiển nhiên $\mathbf{A} \circ \mathbf{B}$ đối xứng. Vậy
$\mathbf{A} \circ \mathbf{B}$ nửa xác định dương. ◻

**Mệnh đề 2.13**. *Cho $k_1, k_2$ là các hàm nhân xác định dương trên
$\mathcal{X}$. Khi đó các hàm sau cũng xác định dương: (i) $k_1 + k_2$;
(ii) $c\,k_1$ với $c \ge 0$; (iii) $k_1 k_2$; (iv)
$k = \lim_{m\to\infty} k_m$ nếu mỗi $k_m$ xác định dương và giới hạn tồn
tại tại mọi điểm; (v) $\exp(k_1)$.*

*Proof.* Cố định $m$, các điểm
$\boldsymbol{x}_1, \dots, \boldsymbol{x}_m$ và
$\boldsymbol{c}\in \mathbb{R}^m$; gọi $\mathbf{K}_1$, $\mathbf{K}_2$ là
ma trận Gram của $k_1$, $k_2$ trên các điểm này. Tính đối xứng của các
hàm mới là hiển nhiên; ta chỉ cần kiểm tra
$\boldsymbol{c}^{\top}\mathbf{K}\boldsymbol{c}\ge 0$ cho ma trận Gram
$\mathbf{K}$ tương ứng.

1.  Ma trận Gram của $k_1 + k_2$ là $\mathbf{K}_1 + \mathbf{K}_2$, và
    $\boldsymbol{c}^{\top}(\mathbf{K}_1 + \mathbf{K}_2)\boldsymbol{c}= \boldsymbol{c}^{\top}\mathbf{K}_1\boldsymbol{c}+ \boldsymbol{c}^{\top}\mathbf{K}_2\boldsymbol{c}\ge 0$.

2.  $\boldsymbol{c}^{\top}(c\mathbf{K}_1)\boldsymbol{c}= c\,\boldsymbol{c}^{\top}\mathbf{K}_1\boldsymbol{c}\ge 0$
    vì $c \ge 0$.

3.  Ma trận Gram của $k_1 k_2$ có phần tử
    $k_1(\boldsymbol{x}_i, \boldsymbol{x}_j)k_2(\boldsymbol{x}_i, \boldsymbol{x}_j)$,
    tức là $\mathbf{K}_1 \circ \mathbf{K}_2$, nửa xác định dương theo Bổ
    đề 2.12.

4.  Với mỗi $m'$,
    $\sum_{i,j} c_i c_j k_{m'}(\boldsymbol{x}_i, \boldsymbol{x}_j) \ge 0$.
    Đây là tổng hữu hạn của các dãy hội tụ, nên khi $m' \to \infty$ nó
    hội tụ về
    $\sum_{i,j} c_i c_j k(\boldsymbol{x}_i, \boldsymbol{x}_j)$. Giới hạn
    của một dãy số không âm thì không âm.

5.  Hàm hằng $1$ xác định dương vì ma trận Gram của nó là
    $\boldsymbol{e}\boldsymbol{e}^{\top}$ và
    $\boldsymbol{c}^{\top}\boldsymbol{e}\boldsymbol{e}^{\top}\boldsymbol{c}= (\sum_i c_i)^2 \ge 0$.
    Theo (iii) và quy nạp, $k_1^p$ xác định dương với mọi
    $p \in \mathbb{N}$. Theo (i), (ii), tổng riêng
    $s_N = \sum_{p=0}^N k_1^p / p!$ xác định dương. Chuỗi Taylor của hàm
    mũ hội tụ tại mọi điểm nên
    $s_N(\boldsymbol{x}, \boldsymbol{z}) \to \exp(k_1(\boldsymbol{x}, \boldsymbol{z}))$,
    và theo (iv), $\exp(k_1)$ xác định dương.

 ◻

**Hệ quả 2.14**. *Với mọi $\gamma > 0$, hàm nhân Gauss
$k(\boldsymbol{x}, \boldsymbol{z}) = \exp(-\gamma\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert^2)$
xác định dương.*

*Proof.* Khai triển
$\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert^2 = \left\lVert \boldsymbol{x} \right\rVert^2 + \left\lVert \boldsymbol{z} \right\rVert^2 - 2\boldsymbol{x}^{\top}\boldsymbol{z}$
được
$$k(\boldsymbol{x}, \boldsymbol{z}) = g(\boldsymbol{x})\, g(\boldsymbol{z})\, \exp(2\gamma\,\boldsymbol{x}^{\top}\boldsymbol{z}), \qquad g(\boldsymbol{x}) = \exp(-\gamma\left\lVert \boldsymbol{x} \right\rVert^2) > 0.$$
Ta chứng minh từng thừa số.

1.  Hàm nhân tuyến tính $\boldsymbol{x}^{\top}\boldsymbol{z}$ xác định
    dương: với ma trận dữ liệu $\mathbf{X}$ (các hàng là
    $\boldsymbol{x}_i^{\top}$), ma trận Gram là
    $\mathbf{X}\mathbf{X}^{\top}$ và
    $\boldsymbol{c}^{\top}\mathbf{X}\mathbf{X}^{\top}\boldsymbol{c}= \left\lVert \mathbf{X}^{\top}\boldsymbol{c} \right\rVert^2 \ge 0$.

2.  Theo Mệnh đề 2.13(ii),
    $2\gamma\,\boldsymbol{x}^{\top}\boldsymbol{z}$ xác định dương; theo
    (v),
    $k'(\boldsymbol{x}, \boldsymbol{z}) = \exp(2\gamma\,\boldsymbol{x}^{\top}\boldsymbol{z})$
    xác định dương.

3.  Hàm $g(\boldsymbol{x})g(\boldsymbol{z})$ xác định dương vì
    $\sum_{i,j} c_i c_j g(\boldsymbol{x}_i) g(\boldsymbol{x}_j) = \bigl(\sum_i c_i g(\boldsymbol{x}_i)\bigr)^2 \ge 0$.
    Theo (iii), tích
    $g(\boldsymbol{x})g(\boldsymbol{z})\,k'(\boldsymbol{x}, \boldsymbol{z}) = k(\boldsymbol{x}, \boldsymbol{z})$
    xác định dương.

 ◻

**Nhận xét 2.15**. Hàm nhân đa thức
$(\boldsymbol{x}^{\top}\boldsymbol{z}+ c)^p$ với $c \ge 0$,
$p \in \mathbb{N}$ cũng xác định dương theo cùng cách:
$\boldsymbol{x}^{\top}\boldsymbol{z}+ c$ là tổng của hàm nhân tuyến tính
và hằng số không âm, rồi áp dụng (iii) $p$ lần. Như vậy cả ba hàm nhân
dùng trong Phần A đều hợp lệ.

## 2.6 B6. Cận sai số kiểm định chéo bỏ-một

**Định lý 2.16** (Vapnik (1995)). *Giả sử dữ liệu khả tách và
$\boldsymbol{\alpha}$ là nghiệm đối ngẫu của SVM lề cứng huấn luyện trên
cả $n$ mẫu. Gọi $f^{(-i)}$ là SVM lề cứng huấn luyện khi bỏ mẫu $i$. Khi
đó
$$\frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\left[y_i f^{(-i)}(\boldsymbol{x}_i) \le 0\right]
  \;\le\; \frac{\left\lvert \{i : \alpha_i > 0\} \right\rvert}{n}.$$*

*Proof.* SVM lề cứng là bài toán (2) với $\boldsymbol{x}_i$ thay bởi
$\phi(\boldsymbol{x}_i)$; giả sử mỗi lớp có ít nhất một mẫu. Lập luận ở
Mục 2.2 (bỏ biến bù, tức ràng buộc $\alpha_i \le C$ biến mất) cho thấy
$(\boldsymbol{w}^\star, b^\star)$ là nghiệm khi và chỉ khi tồn tại
$\boldsymbol{\alpha}$ thỏa KKT:
$$\boldsymbol{w}^\star = \sum_j \alpha_j y_j \phi(\boldsymbol{x}_j), \quad \sum_j \alpha_j y_j = 0, \quad \alpha_j \ge 0, \quad
  y_j f(\boldsymbol{x}_j) \ge 1, \quad \alpha_j\bigl(y_j f(\boldsymbol{x}_j) - 1\bigr) = 0 .$$
Theo Mệnh đề 2.3 (Bước 6, lập luận không đổi trong không gian đặc
trưng), nghiệm $(\boldsymbol{w}^\star, b^\star)$ là duy nhất. Đặt
$\mathcal{S}= \{j : \alpha_j > 0\}$.

*Bước 1 ($\mathcal{S}$ chứa cả hai lớp).*
$\boldsymbol{w}^\star \ne \boldsymbol{0}$ (Mệnh đề 2.3, Bước 1b) nên
$\mathcal{S}\ne \emptyset$. Vì
$\sum_{j \in \mathcal{S}} \alpha_j y_j = 0$ với mọi $\alpha_j > 0$, các
$y_j$ trong $\mathcal{S}$ không thể cùng dấu.

*Bước 2 (bỏ một mẫu không phải vector hỗ trợ).* Lấy
$i \notin \mathcal{S}$, tức $\alpha_i = 0$. Tập dữ liệu $D^{(-i)}$ (bỏ
mẫu $i$) vẫn khả tách và chứa $\mathcal{S}$, nên chứa cả hai lớp. Xét
$(\boldsymbol{w}^\star, b^\star)$ cùng các nhân tử
$(\alpha_j)_{j \ne i}$ cho bài toán lề cứng trên $D^{(-i)}$:

- $\boldsymbol{w}^\star = \sum_{j \ne i} \alpha_j y_j \phi(\boldsymbol{x}_j)$
  và $\sum_{j \ne i}\alpha_j y_j = 0$, vì số hạng thứ $i$ bằng $0$;

- khả thi gốc, $\alpha_j \ge 0$ và bù lệch với $j \ne i$ giữ nguyên từ
  bài toán đầy đủ.

Bài toán lồi với ràng buộc affine nên KKT là điều kiện đủ; do đó
$(\boldsymbol{w}^\star, b^\star)$ là nghiệm, và theo tính duy nhất là
*nghiệm duy nhất* trên $D^{(-i)}$. Vậy $f^{(-i)} = f$.

*Bước 3 (không có lỗi tại mẫu bị bỏ).* Từ khả thi gốc trên bài toán đầy
đủ,
$y_i f^{(-i)}(\boldsymbol{x}_i) = y_i f(\boldsymbol{x}_i) \ge 1 > 0$,
nên mẫu $i$ được dự đoán đúng.

*Bước 4 (đếm).* Lỗi bỏ-một chỉ có thể xảy ra tại $i \in \mathcal{S}$, do
đó
$\sum_i \mathbf{1}\!\left[y_i f^{(-i)}(\boldsymbol{x}_i) \le 0\right] \le \left\lvert \mathcal{S} \right\rvert$.
Chia hai vế cho $n$. ◻

**Nhận xét 2.17**. (1) Nếu nghiệm đối ngẫu không duy nhất, cận đúng với
mọi nghiệm $\boldsymbol{\alpha}$, nên có thể chọn nghiệm có ít vector hỗ
trợ nhất. (2) Với SVM lề mềm, lập luận giống hệt: mẫu có $\alpha_i = 0$
thỏa $y_i f(\boldsymbol{x}_i) \ge 1$ (Định lý 2.5), và bỏ nó đi thì
$(\alpha_j)_{j \ne i}$ vẫn thỏa KKT của bài toán mới. Khi nghiệm đối
ngẫu có ít nhất một vector hỗ trợ tự do, $b^\star$ được xác định duy
nhất nên $f^{(-i)} = f$ và cận vẫn đúng; Mục 4.4 kiểm chứng điều này
bằng thực nghiệm. (3) Sai số bỏ-một là ước lượng gần không chệch của sai
số kiểm tra khi huấn luyện trên $n - 1$ mẫu, nên tỉ lệ vector hỗ trợ cho
một chặn trên dễ tính của sai số tổng quát hóa (Vapnik 1995): mô hình
càng thưa (ít vector hỗ trợ) thì cận càng chặt.

# 3 Cài đặt thuật toán

Toàn bộ các thuật toán trong Phần A được cài đặt từ đầu bằng
Python/NumPy trong thư viện `svmlib`, tuân theo giao diện tương thích
`scikit-learn` (`fit`, `decision_function`, `predict`, `predict_proba`)
để lắp trực tiếp vào `Pipeline` và kiểm định chéo lồng nhau ở Phần C và
Phần D.

## 3.1 A1. Thuật toán SMO

#### Bài toán đối ngẫu và biến gradient.

Theo Định lý 2.5, bài toán đối ngẫu của SVM lề mềm với hàm nhân
$k(\boldsymbol{x}, \boldsymbol{z})$ là cực đại hóa hàm mục tiêu $$
\tag{7}
  D(\boldsymbol{\alpha}) = \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\boldsymbol{\alpha}^{\top}\mathbf{Q}\boldsymbol{\alpha},
  \qquad \text{với } 0 \le \alpha_i \le C,\; \boldsymbol{y}^{\top}\boldsymbol{\alpha}= 0,
$$ trong đó $Q_{ij} = y_i y_j K_{ij}$ và
$K_{ij} = k(\boldsymbol{x}_i, \boldsymbol{x}_j)$. Tương đương với quy
ước của LIBSVM (Chang and Lin 2011), ta cực tiểu hóa
$F(\boldsymbol{\alpha}) = -D(\boldsymbol{\alpha}) = \frac{1}{2}\boldsymbol{\alpha}^{\top}\mathbf{Q}\boldsymbol{\alpha}- \boldsymbol{e}^{\top}\boldsymbol{\alpha}$.
Vector gradient của $F$ là $$
\tag{8}
  \boldsymbol{G} = \nabla F(\boldsymbol{\alpha}) = \mathbf{Q}\boldsymbol{\alpha}- \boldsymbol{e},
  \qquad G_i = y_i\bigl(f(\boldsymbol{x}_i) - b\bigr) - 1.
$$ Khi khởi tạo $\boldsymbol{\alpha}= \boldsymbol{0}$, ta có ngay
$\boldsymbol{G} = -\boldsymbol{e}$. Từ $\boldsymbol{G}$, giá trị hàm mục
tiêu đối ngẫu được tính trực tiếp trong $O(n)$ mà không cần nhân lại
$\mathbf{Q}\boldsymbol{\alpha}$: $$
\tag{9}
  D(\boldsymbol{\alpha}) = -\frac{1}{2}\sum_{i=1}^{n}\alpha_i (G_i - 1).
$$

#### Chọn cặp vi phạm KKT lớn nhất (WSS1).

Dựa trên điều kiện tối ưu KKT dạng tương đương của Keerthi et al. (2001)
và Fan et al. (2005), định nghĩa hai tập chỉ số: $$\begin{align*}
  I_{\mathrm{up}}(\boldsymbol{\alpha})  &= \{t : (y_t = +1 \text{ và } \alpha_t < C) \text{ hoặc } (y_t = -1 \text{ và } \alpha_t > 0)\}, \\
  I_{\mathrm{low}}(\boldsymbol{\alpha}) &= \{t : (y_t = +1 \text{ và } \alpha_t > 0) \text{ hoặc } (y_t = -1 \text{ và } \alpha_t < C)\}.
\end{align*}$$ Tại mỗi vòng lặp, thuật toán chọn cặp $(i, j)$ vi phạm
KKT lớn nhất: $$
\tag{10}
  i = \mathop{\mathrm{arg\,max}}_{t \in I_{\mathrm{up}}(\boldsymbol{\alpha})} (-y_t G_t), \qquad
  j = \mathop{\mathrm{arg\,min}}_{t \in I_{\mathrm{low}}(\boldsymbol{\alpha})} (-y_t G_t),
$$ và dừng khi độ vi phạm
$m(\boldsymbol{\alpha}) - M(\boldsymbol{\alpha}) < \mathrm{tol}$, với
$m(\boldsymbol{\alpha}) = -y_i G_i$ và
$M(\boldsymbol{\alpha}) = -y_j G_j$.

#### Cập nhật giải tích 2 biến và làm tròn biên.

Cố định mọi $\alpha_t$ ($t \notin \{i, j\}$), ràng buộc
$\boldsymbol{y}^{\top}\boldsymbol{\alpha}= 0$ và
$0 \le \alpha_i, \alpha_j \le C$ giới hạn $\alpha_j$ vào đoạn $[L, H]$
(Platt 1998): $$
  [L, H] = \begin{cases}
    \bigl[\max(0, \alpha_j - \alpha_i),\; \min(C, C + \alpha_j - \alpha_i)\bigr], & \text{nếu } y_i \neq y_j, \\
    \bigl[\max(0, \alpha_i + \alpha_j - C),\; \min(C, \alpha_i + \alpha_j)\bigr], & \text{nếu } y_i = y_j.
  \end{cases}
$$ Đặt $\eta = K_{ii} + K_{jj} - 2K_{ij}$; nếu $\eta \le 0$ (do sai số
số học hoặc hai điểm trùng nhau), đặt $\eta = 10^{-12}$ như LIBSVM.
Nghiệm cập nhật là $$
\tag{11}
  \alpha_j^{\text{new}} = \mathrm{clip}\!\left(\alpha_j + \frac{y_j(y_i G_i - y_j G_j)}{\eta},\; L,\; H\right),
  \qquad
  \alpha_i^{\text{new}} = \alpha_i + y_i y_j (\alpha_j - \alpha_j^{\text{new}}).
$$ Một chi tiết kỹ thuật bắt buộc là *làm tròn về đúng biên* với ngưỡng
$\varepsilon = 10^{-12}C$: nếu $\alpha < \varepsilon$ thì gán
$\alpha = 0$, nếu $\alpha > C - \varepsilon$ thì gán $\alpha = C$. Thiếu
bước này, sai số dấu phẩy động để lại các giá trị cỡ $10^{-17}$ khiến
điểm biên vẫn thuộc $I_{\mathrm{up}}/I_{\mathrm{low}}$ và bị chọn lặp
lại vô hạn với bước nhảy bằng $0$.

#### Cập nhật gradient, tính $b$ và các hàm nhân.

Sau khi cập nhật $(\alpha_i, \alpha_j)$, vector $\boldsymbol{G}$ được
cập nhật tăng dần trong $O(n)$ chỉ bằng hai cột $\mathbf{K}_{:, i}$ và
$\mathbf{K}_{:, j}$: $$
\tag{12}
  \boldsymbol{G} \leftarrow \boldsymbol{G} + \boldsymbol{y}\odot \bigl(y_i \Delta\alpha_i \mathbf{K}_{:, i} + y_j \Delta\alpha_j \mathbf{K}_{:, j}\bigr),
$$ trong đó $\Delta\alpha_i = \alpha_i^{\text{new}} - \alpha_i$ và
$\Delta\alpha_j = \alpha_j^{\text{new}} - \alpha_j$. Với $n \le 8000$,
ma trận Gram $\mathbf{K}$ được tính trước bằng phép nhân ma trận vector
hóa; với $n$ lớn hơn (như Mục 4.5), hai cột
$\mathbf{K}_{:, i}, \mathbf{K}_{:, j}$ được tính động trong $O(nd)$ để
bộ nhớ chỉ tốn $O(nd)$. Sau khi hội tụ, hệ số chặn $b$ là trung bình của
$(-y_t G_t)$ trên tập vector hỗ trợ tự do $\{t : 0 < \alpha_t < C\}$;
nếu tập này rỗng, đặt
$b = \frac{1}{2}(m(\boldsymbol{\alpha}) + M(\boldsymbol{\alpha}))$.

Thư viện hỗ trợ ba hàm nhân theo đúng quy ước của `scikit-learn`: tuyến
tính
$k(\boldsymbol{x},\boldsymbol{z}) = \boldsymbol{x}^{\top}\boldsymbol{z}$,
đa thức
$k(\boldsymbol{x},\boldsymbol{z}) = (\gamma\boldsymbol{x}^{\top}\boldsymbol{z}+ c_0)^d$,
và Gauss
$k(\boldsymbol{x},\boldsymbol{z}) = \exp(-\gamma\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert^2)$
tính nhanh qua đẳng thức
$\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert^2 = \left\lVert \boldsymbol{x} \right\rVert^2 + \left\lVert \boldsymbol{z} \right\rVert^2 - 2\boldsymbol{x}^{\top}\boldsymbol{z}$.
Cả ba đều vượt qua kiểm tra tính bán xác định dương (mọi trị riêng của
$\mathbf{K}$ đều $\ge -10^{-10}$).

\
**Đầu vào:** Dữ liệu $\{(\boldsymbol{x}_t, y_t)\}_{t=1}^n$ với
$y_t \in \{-1, +1\}$, tham số $C > 0$, hàm nhân $k$, ngưỡng
$\mathrm{tol}$\
**Đầu ra:** Hệ số đối ngẫu $\boldsymbol{\alpha}$, hệ số chặn $b$, tập
vector hỗ trợ $\mathcal{S}$\
Khởi tạo $\boldsymbol{\alpha}\leftarrow \boldsymbol{0}$,
$\boldsymbol{G} \leftarrow -\boldsymbol{e}$,
$\varepsilon \leftarrow 10^{-12}C$\
**for** $\text{iter} = 1, 2, \dots, \text{max\_iter}$ **do**\
Xác định $I_{\mathrm{up}}(\boldsymbol{\alpha})$,
$I_{\mathrm{low}}(\boldsymbol{\alpha})$ và chọn $(i, j)$ theo (10)\
**if** $-y_i G_i - (-y_j G_j) < \mathrm{tol}$ **then**\
**break** ▷ Đạt điều kiện dừng KKT\
**end if**\
Tính cận $[L, H]$ và
$\eta \leftarrow \max(K_{ii} + K_{jj} - 2K_{ij},\, 10^{-12})$\
Cập nhật $\alpha_j^{\text{new}}, \alpha_i^{\text{new}}$ theo (11) và làm
tròn biên theo ngưỡng $\varepsilon$\
$\Delta\alpha_i \leftarrow \alpha_i^{\text{new}} - \alpha_i$,
$\Delta\alpha_j \leftarrow \alpha_j^{\text{new}} - \alpha_j$\
$\alpha_i \leftarrow \alpha_i^{\text{new}}$,
$\alpha_j \leftarrow \alpha_j^{\text{new}}$\
Cập nhật $\boldsymbol{G}$ theo (12) dùng hai cột
$\mathbf{K}_{:, i}, \mathbf{K}_{:, j}$\
**end for**\
Tính $b$ từ tập $\{t : 0 < \alpha_t < C\}$ (hoặc
$\frac{1}{2}(m(\boldsymbol{\alpha}) + M(\boldsymbol{\alpha}))$ nếu
rỗng); $\mathcal{S}\leftarrow \{t : \alpha_t > \varepsilon\}$

Hình 1 minh họa đường hội tụ của SMO trên tập dữ liệu Moons ($n = 300$,
$\mathrm{tol} = 10^{-6}$). Hàm mục tiêu đối ngẫu
$D(\boldsymbol{\alpha})$ tăng đơn điệu và tiệm cận nhanh giá trị tối ưu;
với $C$ lớn hơn ($C=10$) hoặc hàm nhân đa thức bậc 3, số vòng lặp tăng
lên ($1\,137$ và $902$ vòng so với $160$ vòng ở RBF $C=1$) nhưng độ vi
phạm KKT $m(\boldsymbol{\alpha}) - M(\boldsymbol{\alpha})$ đều giảm ổn
định xuống dưới $10^{-6}$.

![](figures/A1_convergence.png)

**Hình 1:** Đường hội tụ hàm mục tiêu đối ngẫu $D(\boldsymbol{\alpha})$
(trái) và độ vi phạm điều kiện KKT theo thang log (phải) của thuật toán
SMO trên tập Moons ($n=300$, $\mathrm{tol}=10^{-6}$).

## 3.2 A2. Hạ tọa độ đối ngẫu và hồi quy Ridge hàm nhân

#### Hạ tọa độ đối ngẫu (DCD) cho SVM tuyến tính.

Với SVM tuyến tính trên dữ liệu lớn, Hsieh et al. (2008) loại bỏ ràng
buộc đẳng thức $\boldsymbol{y}^{\top}\boldsymbol{\alpha}= 0$ bằng cách
gộp hệ số chặn $b$ vào vector trọng số: mở rộng mỗi mẫu thành
$\tilde{\boldsymbol{x}}_i = (\boldsymbol{x}_i^{\top}, 1)^{\top}\in \mathbb{R}^{d+1}$
và $\tilde{\boldsymbol{w}} = (\boldsymbol{w}^{\top}, b)^{\top}$. Bài
toán đối ngẫu chỉ còn ràng buộc hộp $0 \le \alpha_i \le C$: $$
\tag{13}
  \min_{\boldsymbol{0}\le \boldsymbol{\alpha}\le C\boldsymbol{e}}\; \frac{1}{2}\left\lVert \sum_{i=1}^{n} \alpha_i y_i \tilde{\boldsymbol{x}}_i \right\rVert^2 - \sum_{i=1}^{n} \alpha_i.
$$ *Lưu ý:* cách mở rộng này chính quy hóa cả hệ số chặn $b$ (thêm
$\frac{1}{2}b^2$ vào hàm mục tiêu gốc), tương đồng với
`LinearSVC(loss="hinge", dual=True)` của LIBLINEAR nhưng khác nhẹ với
SMO (vốn không phạt $b$).

Ưu điểm cốt lõi của DCD là duy trì trực tiếp
$\tilde{\boldsymbol{w}} = \sum_i \alpha_i y_i \tilde{\boldsymbol{x}}_i$.
Ở mỗi bước duyệt tọa độ $i$ (theo hoán vị ngẫu nhiên từng epoch), đạo
hàm riêng
$G = y_i \tilde{\boldsymbol{w}}^{\top}\tilde{\boldsymbol{x}}_i - 1$ và
bước cập nhật $$
  \alpha_i^{\text{new}} = \mathrm{clip}\!\left(\alpha_i - \frac{G}{\left\lVert \tilde{\boldsymbol{x}}_i \right\rVert^2},\; 0,\; C\right),
  \qquad
  \tilde{\boldsymbol{w}} \leftarrow \tilde{\boldsymbol{w}} + (\alpha_i^{\text{new}} - \alpha_i) y_i \tilde{\boldsymbol{x}}_i
$$ chỉ tốn $O(d)$ phép toán. Gradient chiếu $PG$ bằng $0$ khi biến đã
nằm ở biên và gradient hướng ra ngoài biên; thuật toán kết hợp kỹ thuật
thu gọn tập hoạt động (*active-set shrinking*) của Hsieh et al. (2008)
và dừng khi $PG_{\max} - PG_{\min} \le \mathrm{tol}$ trên toàn bộ $n$
mẫu (Thuật toán 2).

\
**Đầu vào:** Dữ liệu mở rộng
$\{\tilde{\boldsymbol{x}}_i, y_i\}_{i=1}^n$,
$Q_{ii} = \left\lVert \tilde{\boldsymbol{x}}_i \right\rVert^2$, tham số
$C > 0$, ngưỡng $\mathrm{tol}$\
**Đầu ra:**
$\tilde{\boldsymbol{w}} = (\boldsymbol{w}^{\top}, b)^{\top}$,
$\boldsymbol{\alpha}$\
Khởi tạo $\boldsymbol{\alpha}\leftarrow \boldsymbol{0}$,
$\tilde{\boldsymbol{w}} \leftarrow \boldsymbol{0}$, tập hoạt động
$A \leftarrow \{1, \dots, n\}$, $M_{\text{old}} \leftarrow +\infty$,
$m_{\text{old}} \leftarrow -\infty$\
**for** $\text{epoch} = 1, 2, \dots, \text{max\_iter}$ **do**\
$M_{\text{new}} \leftarrow -\infty$,
$m_{\text{new}} \leftarrow +\infty$\
**for** mỗi $i$ theo hoán vị ngẫu nhiên của $A$ **do**\
$G \leftarrow y_i \tilde{\boldsymbol{w}}^{\top}\tilde{\boldsymbol{x}}_i - 1$\
Nếu ($\alpha_i = 0$ và $G > M_{\text{old}}$) hoặc ($\alpha_i = C$ và
$G < m_{\text{old}}$): loại $i$ khỏi $A$, tiếp tục\
Tính gradient chiếu $PG$; cập nhật
$M_{\text{new}} \leftarrow \max(M_{\text{new}}, PG)$,
$m_{\text{new}} \leftarrow \min(m_{\text{new}}, PG)$\
**if** $\left\lvert PG \right\rvert > 10^{-12}$ **then**\
$\alpha_i^{\text{new}} \leftarrow \mathrm{clip}(\alpha_i - G/Q_{ii},\, 0,\, C)$\
$\tilde{\boldsymbol{w}} \leftarrow \tilde{\boldsymbol{w}} + (\alpha_i^{\text{new}} - \alpha_i) y_i \tilde{\boldsymbol{x}}_i$;
$\alpha_i \leftarrow \alpha_i^{\text{new}}$\
**end if**\
**end for**\
**if** $M_{\text{new}} - m_{\text{new}} \le \mathrm{tol}$ **then**\
Nếu $\left\lvert A \right\rvert = n$ thì **break**; ngược lại khôi phục
$A \leftarrow \{1, \dots, n\}$, $M_{\text{old}} \leftarrow +\infty$,
$m_{\text{old}} \leftarrow -\infty$\
**else**\
$M_{\text{old}} \leftarrow M_{\text{new}}$ (nếu $>0$, else $+\infty$);
$m_{\text{old}} \leftarrow m_{\text{new}}$ (nếu $<0$, else $-\infty$)\
**end if**\
**end for**

#### Hồi quy Ridge hàm nhân (KRR).

Bài toán hồi quy bình phương tối thiểu có chính quy hóa trong RKHS
$\mathcal{H}_k$ cực tiểu hóa
$\frac{1}{2}\sum_{i=1}^n (y_i - f(\boldsymbol{x}_i))^2 + \frac{\lambda}{2}\left\lVert f \right\rVert_{\mathcal{H}_k}^2$.
Theo định lý biểu diễn,
$f(\boldsymbol{x}) = \sum_{i=1}^n \alpha_i k(\boldsymbol{x}_i, \boldsymbol{x})$
với nghiệm dạng đóng thỏa mãn hệ phương trình tuyến tính đối xứng xác
định dương: $$
\tag{14}
  (\mathbf{K}+ \lambda \mathbf{I})\boldsymbol{\alpha}= \boldsymbol{y}.
$$ Trong `svmlib/krr.py`, hệ (14) được giải trực tiếp bằng phân rã
Cholesky (`scipy.linalg.cho_factor` và `cho_solve`, dự phòng
`np.linalg.solve` nếu $\lambda = 0$), tránh hoàn toàn việc tính ma trận
nghịch đảo tường minh để đảm bảo ổn định số học.

## 3.3 A3. Mở rộng đa lớp và Platt scaling

#### Chiến lược đa lớp OvO và OvR.

Thư viện `svmlib/multiclass.py` cài đặt hai chiến lược mở rộng từ SVM
nhị phân cho bài toán $K$ lớp:

- **Một-đấu-một (OvO):** huấn luyện $\binom{K}{2}$ bộ phân loại nhị phân
  cho từng cặp lớp $(c_i, c_j)$. Khi dự đoán, mỗi bộ phân loại bỏ một
  phiếu cho lớp thắng; nếu xảy ra hòa phiếu, lớp có tổng giá trị hàm
  quyết định $\sum f_{ij}(\boldsymbol{x})$ lớn hơn được chọn.

- **Một-đấu-phần còn lại (OvR):** huấn luyện $K$ bộ phân loại nhị phân
  (lớp $c$ mang nhãn $+1$, các lớp còn lại $-1$) và dự đoán lớp
  $\mathop{\mathrm{arg\,max}}_{c} f_c(\boldsymbol{x})$.

#### Platt scaling và xác suất đa lớp.

Để biến đầu ra không hiệu chỉnh $f(\boldsymbol{x})$ thành xác suất hậu
nghiệm, Platt (1999) khớp mô hình logistic $$
\tag{15}
  P(y = +1 \mid f) = \frac{1}{1 + \exp(A f + B)},
$$ với hai tham số $(A, B)$ tìm bằng cách cực tiểu hóa hàm mất mát
log-likelihood âm trên các nhãn mục tiêu đã làm mịn
$t_+ = \frac{N_+ + 1}{N_+ + 2}$ và $t_- = \frac{1}{N_- + 2}$ nhằm tránh
quá khớp khi dữ liệu khả tách. Thư viện `svmlib/platt.py` cài đặt phương
pháp Newton có tìm kiếm đường lui (*backtracking line search*) ổn định
số học theo Lin et al. (2007). Quan trọng là các giá trị $f_i$ dùng để
khớp $(A, B)$ được tạo ra từ *kiểm định chéo nội bộ 5-fold phân tầng*
(out-of-fold), không lấy trực tiếp trên tập huấn luyện.

Với bài toán đa lớp, OvR chuẩn hóa trực tiếp vector xác suất Platt từng
lớp để tổng bằng $1$; trong khi OvO kết hợp ma trận xác suất từng cặp
$r_{ij} = P(y = c_i \mid y \in \{c_i, c_j\}, \boldsymbol{x})$ bằng thuật
toán *pairwise coupling* (Thuật toán 2 của Wu et al. (2004)) giải bài
toán tối ưu lồi tìm vector xác suất $\boldsymbol{p}$ thỏa mãn
$\sum_{k=1}^K p_k = 1$.

Hình 2 trình bày biểu đồ độ tin cậy (*reliability diagram*) và chỉ số
Brier score. Trên bài toán nhị phân Moons ($n_{\mathrm{test}} = 200$),
Platt scaling đưa đường hiệu chỉnh sát đường chéo lý tưởng và giảm Brier
score từ $0.0789$ (dùng sigmoid thô $\sigma(f)$) xuống $0.0514$. Trên
bài toán 5 lớp ($n_{\mathrm{test}} = 180$), cả OvO + pairwise coupling
(độ chính xác $83.9\%$, Brier $0.2251$) lẫn OvR (độ chính xác $83.3\%$,
Brier $0.2180$) đều cho xác suất hiệu chỉnh tốt, sẵn sàng dùng cho
ngưỡng từ chối dự đoán ở Phần D5.

![](figures/A3_calibration.png)

**Hình 2:** Biểu đồ độ tin cậy (Reliability Diagram) và chỉ số Brier
score của Platt scaling cho phân loại nhị phân (trái) và đa lớp 5 lớp
với OvO + pairwise coupling và OvR (phải).

## 3.4 A4. Đối chiếu với LIBSVM

Để kiểm chứng tính đúng đắn của cài đặt, bộ kiểm thử tự động
`tests/test_vs_libsvm.py` (48 ca kiểm thử `pytest`) đối chiếu trực tiếp
`svmlib` với LIBSVM (Chang and Lin 2011) thông qua `scikit-learn`
(Pedregosa et al. 2011). Cả hai bên đều dùng ngưỡng dừng chặt
$\mathrm{tol} = 10^{-6}$ và truyền tường minh các tham số
$\gamma, d, c_0$. Hàm mục tiêu đối ngẫu phía `sklearn` được tính lại
bằng
$\sum_s \left\lvert \alpha_s y_s \right\rvert - \frac{1}{2}(\boldsymbol{\alpha}_{\mathcal{S}}\odot\boldsymbol{y}_{\mathcal{S}})^{\top}\mathbf{K}_{\mathcal{S}\mathcal{S}}(\boldsymbol{\alpha}_{\mathcal{S}}\odot\boldsymbol{y}_{\mathcal{S}})$,
và tập vector hỗ trợ được lọc theo ngưỡng $\alpha_i > 10^{-6}C$.

Toàn bộ 48/48 ca kiểm thử đều đạt (`PASSED`):

- **Hàm nhân và bài giải tay C1:** Cả 3 hàm nhân khớp
  `sklearn.metrics.pairwise` tới sai số $< 10^{-12}$ và đều bán xác định
  dương. Trên dữ liệu bài C1, SMO hội tụ đúng về
  $\boldsymbol{w}= (1, 1)^{\top}$, $b = -1$,
  $\boldsymbol{\alpha}= (0.5, 0.5, 1)^{\top}$,
  $D(\boldsymbol{\alpha}) = 1$, cả 3 điểm đều là vector hỗ trợ.

- **SMO nhị phân so với LIBSVM (36 cấu hình = 4 bộ dữ liệu $\times$ 3
  hàm nhân $\times$ 3 giá trị $C \in \{0.1, 1, 10\}$):** Sai lệch tương
  đối hàm mục tiêu đối ngẫu lớn nhất chỉ là $7.69 \times 10^{-12}$ (thấp
  hơn rất nhiều ngưỡng yêu cầu $10^{-4}$),
  $\max\left\lvert \Delta b \right\rvert = 4.96 \times 10^{-6}$, tập
  vector hỗ trợ trùng khớp hoàn toàn ở cả 36/36 cấu hình
  ($\left\lvert \mathcal{S}_{\text{svmlib}} \triangle \mathcal{S}_{\text{LIBSVM}} \right\rvert = 0$),
  và dự đoán khớp $100\%$ trên tất cả các mẫu. Bảng 2 trích dẫn 12 cấu
  hình đại diện (4 bộ dữ liệu $\times$ 3 hàm nhân tại $C = 1.0$) cùng
  dòng tổng hợp cực đại trên toàn bộ 36 cấu hình.

- **DCD, KRR và đa lớp:** `LinearSVMDCD` khớp
  `LinearSVC(loss="hinge", dual=True)` trên Breast Cancer với sai lệch
  hàm mục tiêu gốc $< 10^{-3}$ và độ khớp dự đoán $\ge 99\%$;
  `KernelRidge` khớp `sklearn.kernel_ridge.KernelRidge` với sai số tuyệt
  đối $< 10^{-8}$; `SVC` đa lớp OvO khớp $100\%$ dự đoán của LIBSVM trên
  cả Iris và Wine khi lắp trong `Pipeline(StandardScaler, SVC)`.

**Bảng 2:** Đối chiếu `svmlib.SVC` với LIBSVM (`sklearn.svm.SVC`) tại
$\mathrm{tol}=10^{-6}$ (12 cấu hình đại diện ở $C=1.0$ và tổng hợp toàn
bộ 36 cấu hình).

| Bộ dữ liệu | Hàm nhân | $D_{\text{svmlib}}$ | $\frac{\left\lvert D_{\text{svmlib}} - D_{\text{LIBSVM}} \right\rvert}{\max(1, \left\lvert D_{\text{LIBSVM}} \right\rvert)}$ | $\left\lvert \Delta b \right\rvert$ | $n_{\mathrm{SV}}$ (chênh) | Khớp dự đoán | Vòng SMO |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Moons ($n=200$) | linear | 65.226694 | $4.68 \times 10^{-13}$ | $2.78 \times 10^{-6}$ | 70 (0) | 100.0% | 345 |
| Moons ($n=200$) | poly | 21.587039 | $8.23 \times 10^{-15}$ | $1.17 \times 10^{-6}$ | 32 (0) | 100.0% | 318 |
| Moons ($n=200$) | rbf | 27.790313 | $2.49 \times 10^{-14}$ | $1.92 \times 10^{-7}$ | 45 (0) | 100.0% | 161 |
| Breast Cancer ($n=569$) | linear | 26.525455 | $4.84 \times 10^{-13}$ | $1.02 \times 10^{-7}$ | 40 (0) | 100.0% | 5 828 |
| Breast Cancer ($n=569$) | poly | 24.963312 | $1.25 \times 10^{-13}$ | $2.69 \times 10^{-7}$ | 69 (0) | 100.0% | 3 601 |
| Breast Cancer ($n=569$) | rbf | 59.752115 | $4.36 \times 10^{-14}$ | $9.55 \times 10^{-8}$ | 146 (0) | 100.0% | 752 |
| Iris nhị phân ($n=100$) | linear | 0.619028 | $1.93 \times 10^{-12}$ | $6.32 \times 10^{-8}$ | 4 (0) | 100.0% | 42 |
| Iris nhị phân ($n=100$) | poly | 0.223990 | $1.01 \times 10^{-13}$ | $8.35 \times 10^{-8}$ | 6 (0) | 100.0% | 100 |
| Iris nhị phân ($n=100$) | rbf | 3.767773 | $2.29 \times 10^{-12}$ | $1.73 \times 10^{-7}$ | 26 (0) | 100.0% | 539 |
| Synthetic ($n=180$) | linear | 86.565863 | $3.45 \times 10^{-15}$ | $7.97 \times 10^{-7}$ | 90 (0) | 100.0% | 7 547 |
| Synthetic ($n=180$) | poly | 30.037510 | $1.03 \times 10^{-13}$ | $4.09 \times 10^{-7}$ | 63 (0) | 100.0% | 2 684 |
| Synthetic ($n=180$) | rbf | 57.707161 | $5.80 \times 10^{-14}$ | $8.64 \times 10^{-9}$ | 110 (0) | 100.0% | 664 |
| **Tổng hợp 36 cấu hình ($C \in \{0.1, 1, 10\}$)** |  | **---** | $\mathbf{\le 7.69 \times 10^{-12}}$ | $\mathbf{\le 4.96 \times 10^{-6}}$ | **chênh 0/36** | **100.0%** | **24--48 587** |

**Nhận xét 3.1**. LIBSVM sử dụng chiến lược chọn cặp bậc hai WSS2 (Fan
et al. 2005) thay vì bậc nhất WSS1 nên đường hội tụ và số vòng lặp khác
với cài đặt của chúng tôi; tuy nhiên do bài toán đối ngẫu (7) là bài
toán lồi, nghiệm tối ưu cuối cùng trùng khớp hoàn toàn trong sai số cho
phép. Tương tự, xác suất Platt của `sklearn` dùng chia fold ngẫu nhiên
nội bộ riêng nên không khớp tuyệt đối từng chữ số thập phân, nhưng đều
hội tụ về cùng phân phối xác suất hiệu chỉnh.

# 4 Bài tập và thực nghiệm

## 4.1 C1. Giải tay SVM lề cứng

**Đề bài.** Lớp dương gồm $(2, 0)$ và $(0, 2)$, lớp âm gồm $(0, 0)$.
Giải tay SVM lề cứng: xác định $\boldsymbol{w}$, $b$, độ rộng lề, các
nhân tử Lagrange và kiểm tra toàn bộ điều kiện KKT.

**Lời giải.** Đặt $\boldsymbol{x}_1 = (2, 0)$,
$\boldsymbol{x}_2 = (0, 2)$ với $y_1 = y_2 = +1$ và
$\boldsymbol{x}_3 = (0, 0)$ với $y_3 = -1$. Bài toán lề cứng (2) là
$$\min_{\boldsymbol{w}, b} \tfrac12(w_1^2 + w_2^2) \quad\text{với}\quad
  2w_1 + b \ge 1, \quad 2w_2 + b \ge 1, \quad -b \ge 1 .$$

*Giải trực tiếp bài toán gốc.* Ràng buộc thứ ba cho $b \le -1$, nên hai
ràng buộc đầu cho $w_1 \ge (1 - b)/2 \ge 1$ và $w_2 \ge 1$. Do đó
$\frac12\left\lVert \boldsymbol{w} \right\rVert^2 \ge \frac12(1 + 1) = 1$,
dấu bằng khi và chỉ khi $w_1 = w_2 = 1$ và $b = -1$. Vậy nghiệm duy nhất
là
$$\boldsymbol{w}^\star = (1, 1), \qquad b^\star = -1, \qquad f(\boldsymbol{x}) = x_1 + x_2 - 1 .$$
Siêu phẳng tách là đường thẳng $x_1 + x_2 = 1$, nằm chính giữa gốc tọa
độ và đoạn nối hai điểm dương.

*Độ rộng lề.* Khoảng cách từ mỗi điểm tới siêu phẳng là
$\left\lvert f(\boldsymbol{x}_i) \right\rvert/\left\lVert \boldsymbol{w}^\star \right\rVert = 1/\sqrt2$
(Mệnh đề 2.1), nên lề hình học bằng
$1/\left\lVert \boldsymbol{w}^\star \right\rVert = 1/\sqrt2 \approx 0{,}707$
và độ rộng cả dải lề (giữa hai đường $f = \pm 1$) là
$2/\left\lVert \boldsymbol{w}^\star \right\rVert = \sqrt2 \approx 1{,}414$.

*Nhân tử Lagrange qua bài toán đối ngẫu.* Với hàm nhân tuyến tính,
$\sum_i \alpha_i y_i \boldsymbol{x}_i = (2\alpha_1, 2\alpha_2)$ (vì
$\boldsymbol{x}_3 = \boldsymbol{0}$), và ràng buộc
$\sum_i \alpha_i y_i = 0$ cho $\alpha_3 = \alpha_1 + \alpha_2$. Bài toán
đối ngẫu (4) (không có cận trên $C$) trở thành
$$\max_{\alpha_1, \alpha_2 \ge 0} \; D= \alpha_1 + \alpha_2 + \alpha_3 - \tfrac12\left\lVert (2\alpha_1, 2\alpha_2) \right\rVert^2
  = 2(\alpha_1 + \alpha_2) - 2\alpha_1^2 - 2\alpha_2^2 .$$ Hàm này lõm,
đạo hàm riêng $2 - 4\alpha_1 = 0$ và $2 - 4\alpha_2 = 0$ cho
$\alpha_1 = \alpha_2 = \frac12$, thỏa $\alpha \ge 0$, nên đây là cực đại
toàn cục. Suy ra
$$\boldsymbol{\alpha}^\star = \bigl(\tfrac12, \tfrac12, 1\bigr), \qquad D(\boldsymbol{\alpha}^\star) = 1 .$$
Từ nhân tử khôi phục được
$\boldsymbol{w}^\star = \sum_i \alpha_i y_i \boldsymbol{x}_i = (1, 1)$,
và từ vector hỗ trợ $\boldsymbol{x}_3$:
$y_3(\boldsymbol{w}^{\star\top}\boldsymbol{x}_3 + b) = 1 \Rightarrow b^\star = -1$,
khớp với lời giải trực tiếp. Cả ba điểm có $\alpha_i > 0$ nên đều là
vector hỗ trợ.

*Kiểm tra toàn bộ điều kiện KKT.*

**Bảng 3:** Kiểm tra điều kiện KKT cho bài C1
($f(\boldsymbol{x}) = x_1 + x_2 - 1$)

| $i$ | $\boldsymbol{x}_i$ | $y_i$ | $\alpha_i^\star$ | $y_i f(\boldsymbol{x}_i)$ | $\alpha_i^\star\bigl(y_i f(\boldsymbol{x}_i) - 1\bigr)$ |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | $(2, 0)$ | $+1$ | $1/2$ | $1$ | $0$ |
| 2 | $(0, 2)$ | $+1$ | $1/2$ | $1$ | $0$ |
| 3 | $(0, 0)$ | $-1$ | $1$ | $1$ | $0$ |

- Khả thi gốc: $y_i f(\boldsymbol{x}_i) = 1 \ge 1$ với mọi $i$ (cả ba
  điểm nằm đúng trên lề).

- Khả thi đối ngẫu: $\alpha_i^\star \ge 0$.

- Điều kiện dừng:
  $\sum_i \alpha_i^\star y_i \boldsymbol{x}_i = \frac12(2, 0) + \frac12(0, 2) - 1\cdot(0, 0) = (1, 1) = \boldsymbol{w}^\star$
  và $\sum_i \alpha_i^\star y_i = \frac12 + \frac12 - 1 = 0$.

- Bù lệch: cột cuối của Bảng 3 bằng $0$.

- Khe đối ngẫu bằng $0$:
  $\frac12\left\lVert \boldsymbol{w}^\star \right\rVert^2 = 1 = D(\boldsymbol{\alpha}^\star)$.

*Đối chiếu bằng số.* Chạy `svmlib.SVC` (SMO của Mục 3) với hàm nhân
tuyến tính và $C = 10^6$ (xấp xỉ lề cứng) cho đúng
$\boldsymbol{\alpha}= (0{,}5;\, 0{,}5;\, 1)$, $\boldsymbol{w}= (1, 1)$,
$b = -1$, $D= 1$; LIBSVM cho cùng kết quả (script
`experiments/c1_c3_check.py`).

## 4.2 C2. Bài toán XOR và ánh xạ đặc trưng

**Đề bài.** Chứng minh bài toán XOR không khả tách tuyến tính trong
$\mathbb{R}^2$; tìm ánh xạ đặc trưng tường minh $\phi$ với
$\phi(\boldsymbol{x})^{\top}\phi(\boldsymbol{z}) = (\boldsymbol{x}^{\top}\boldsymbol{z}+ 1)^2$
và một siêu phẳng tách trong không gian đặc trưng.

**Lời giải.** Mã hóa hai giá trị logic $\{0, 1\}$ thành $\{-1, +1\}$.
Bốn điểm XOR là
$$\boldsymbol{x}_1 = (1, 1),\; \boldsymbol{x}_2 = (-1, -1) \text{ với } y = -1; \qquad
  \boldsymbol{x}_3 = (1, -1),\; \boldsymbol{x}_4 = (-1, 1) \text{ với } y = +1,$$
tức là $y = -x_1 x_2$ (hai tọa độ khác nhau thì XOR bằng $1$). Phép mã
hóa $t \mapsto 2t - 1$ là song ánh affine, mà ảnh của một siêu phẳng qua
song ánh affine vẫn là siêu phẳng, nên kết luận về tính khả tách không
phụ thuộc vào cách mã hóa.

*XOR không khả tách tuyến tính.* Giả sử có $(\boldsymbol{w}, b)$ với
$y_i(\boldsymbol{w}^{\top}\boldsymbol{x}_i + b) > 0$ cho cả bốn điểm.
Cộng hai bất đẳng thức của lớp dương:
$(w_1 - w_2 + b) + (-w_1 + w_2 + b) = 2b > 0$. Cộng hai bất đẳng thức
của lớp âm: $-(w_1 + w_2 + b) - (-w_1 - w_2 + b) = -2b > 0$. Hai kết quả
mâu thuẫn, nên không tồn tại siêu phẳng tách. Về hình học: trung điểm
của hai điểm dương và trung điểm của hai điểm âm trùng nhau (đều là gốc
tọa độ), nên bao lồi của hai lớp giao nhau.

*Ánh xạ đặc trưng tường minh.* Khai triển
$$(\boldsymbol{x}^{\top}\boldsymbol{z}+ 1)^2 = (x_1 z_1 + x_2 z_2 + 1)^2
  = x_1^2 z_1^2 + x_2^2 z_2^2 + 2x_1x_2 z_1z_2 + 2x_1z_1 + 2x_2z_2 + 1 .$$
Mỗi số hạng là tích của một hàm của $\boldsymbol{x}$ với cùng hàm đó của
$\boldsymbol{z}$, nên với
$$\phi(\boldsymbol{x}) = \bigl(x_1^2,\; x_2^2,\; \sqrt2\,x_1x_2,\; \sqrt2\,x_1,\; \sqrt2\,x_2,\; 1\bigr) \in \mathbb{R}^6$$
ta có
$\phi(\boldsymbol{x})^{\top}\phi(\boldsymbol{z}) = (\boldsymbol{x}^{\top}\boldsymbol{z}+ 1)^2$.

*Siêu phẳng tách trong không gian đặc trưng.* Tọa độ thứ ba của $\phi$
là $\sqrt2\,x_1x_2 = -\sqrt2\,y$ trên dữ liệu. Chọn
$$\boldsymbol{v} = \bigl(0, 0, -\tfrac{1}{\sqrt2}, 0, 0, 0\bigr), \qquad c = 0
  \quad\Longrightarrow\quad \boldsymbol{v}^{\top}\phi(\boldsymbol{x}) + c = -x_1x_2 .$$
Khi đó
$y_i(\boldsymbol{v}^{\top}\phi(\boldsymbol{x}_i) + c) = y_i^2 = 1 > 0$
với cả bốn điểm, nên siêu phẳng
$\{\boldsymbol{u} \in \mathbb{R}^6 : \boldsymbol{v}^{\top}\boldsymbol{u} = 0\}$
tách đúng dữ liệu.

*Đây chính là siêu phẳng lề cực đại.* Với
$k(\boldsymbol{x}, \boldsymbol{z}) = (\boldsymbol{x}^{\top}\boldsymbol{z}+ 1)^2$,
ma trận Gram của bốn điểm là
$\mathbf{K}= 8\mathbf{I}+ \boldsymbol{e}\boldsymbol{e}^{\top}$ (đường
chéo bằng $(2 + 1)^2 = 9$, các phần tử khác bằng $1$). Do đối xứng, thử
$\alpha_i = a$ với mọi $i$: vì $\sum_i y_i = 0$,
$\mathbf{Q}= (\boldsymbol{y}\boldsymbol{y}^{\top}) \circ \mathbf{K}= 8\mathbf{I}+ \boldsymbol{y}\boldsymbol{y}^{\top}$
và
$\boldsymbol{\alpha}^{\top}\mathbf{Q}\boldsymbol{\alpha}= a^2(32 + (\boldsymbol{e}^{\top}\boldsymbol{y})^2) = 32a^2$,
nên $D= 4a - 16a^2$, cực đại tại $a = \frac18$. Điểm này là nghiệm thật
của bài toán đối ngẫu, không chỉ tốt nhất trong các điểm đối xứng:
gradient
$\boldsymbol{e}- \mathbf{Q}\boldsymbol{\alpha}= (1 - 8a)\boldsymbol{e}= \boldsymbol{0}$
tại $a = \frac18$, ràng buộc $\sum_i \alpha_i y_i = 0$ thỏa mãn, và $D$
lõm. Khi đó
$\boldsymbol{w}= \sum_i \alpha_i y_i \phi(\boldsymbol{x}_i) = \bigl(0, 0, -\tfrac{1}{\sqrt2}, 0, 0, 0\bigr) = \boldsymbol{v}$
và $b = 0$ (mọi điểm là vector hỗ trợ với
$y_i f(\boldsymbol{x}_i) = 1$). Hàm quyết định trong không gian gốc là
$f(\boldsymbol{x}) = -x_1x_2$: biên quyết định là hai trục tọa độ, độ
rộng lề trong không gian đặc trưng là
$2/\left\lVert \boldsymbol{w} \right\rVert = 2\sqrt2$. Kết quả này cũng
được SMO của Mục 3 tìm lại bằng số (`experiments/c1_c3_check.py`).

## 4.3 C3. Một hàm không phải hàm nhân xác định dương

**Đề bài.** Chứng minh
$k(\boldsymbol{x}, \boldsymbol{z}) = \left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert$
không là hàm nhân xác định dương bằng một phản ví dụ.

**Lời giải.** Theo Định nghĩa 2.11, chỉ cần một bộ điểm và một vector hệ
số làm dạng toàn phương âm. Lấy hai điểm phân biệt bất kỳ
$\boldsymbol{x}_1 \ne \boldsymbol{x}_2$ và đặt
$d = \left\lVert \boldsymbol{x}_1 - \boldsymbol{x}_2 \right\rVert > 0$.
Ma trận Gram là
$$\mathbf{K}= \begin{pmatrix} k(\boldsymbol{x}_1, \boldsymbol{x}_1) & k(\boldsymbol{x}_1, \boldsymbol{x}_2) \\ k(\boldsymbol{x}_2, \boldsymbol{x}_1) & k(\boldsymbol{x}_2, \boldsymbol{x}_2) \end{pmatrix}
      = \begin{pmatrix} 0 & d \\ d & 0 \end{pmatrix}.$$ Với
$\boldsymbol{c}= (1, -1)$:
$\boldsymbol{c}^{\top}\mathbf{K}\boldsymbol{c}= 0 - d - d + 0 = -2d < 0$.
Vậy $k$ không xác định dương. Ví dụ cụ thể: $\boldsymbol{x}_1 = 0$,
$\boldsymbol{x}_2 = 1$ trên $\mathbb{R}$ cho
$\mathbf{K}= \bigl(\begin{smallmatrix} 0 & 1 \\ 1 & 0\end{smallmatrix}\bigr)$
có trị riêng $\pm 1$ và
$\boldsymbol{c}^{\top}\mathbf{K}\boldsymbol{c}= -2$.

**Nhận xét 4.1**. Có một cách nhận ra nhanh: mọi hàm nhân xác định dương
đều thỏa bất đẳng thức Cauchy--Schwarz
$k(\boldsymbol{x}, \boldsymbol{z})^2 \le k(\boldsymbol{x}, \boldsymbol{x})\,k(\boldsymbol{z}, \boldsymbol{z})$
(vì ma trận Gram $2 \times 2$ có định thức không âm). Ở đây vế phải bằng
$0$ còn vế trái bằng $d^2 > 0$. Ngược lại,
$\exp(-\gamma\left\lVert \boldsymbol{x}- \boldsymbol{z} \right\rVert)$
(hàm nhân Laplace) lại xác định dương; dấu trừ và hàm mũ là then chốt.

## 4.4 C4. Ảnh hưởng của $C$ và $\gamma$

#### Thiết lập.

Mọi mô hình là SVM hàm nhân Gauss huấn luyện bằng SMO của Mục 3
(`svmlib.SVC`, $\mathrm{tol} = 10^{-3}$), trên hai bộ dữ liệu: *moons*
($n = 200$, $d = 2$, nhiễu $0{,}25$, hai lớp cân bằng) và *breast
cancer* ($n = 569$, $d = 30$, $37{,}3\%$ mẫu ác tính). Đặc trưng được
chuẩn hóa về trung bình $0$, phương sai $1$. Lưới gồm
$C \in \{10^{-2}, \dots, 10^{3}\}$ và
$\gamma \in \{10^{-3}, \dots, 10\}$ (6 × 5 = 30 cấu hình). Với mỗi cấu
hình ta đo:

- trên toàn bộ dữ liệu: số vector hỗ trợ $n_{\mathrm{SV}}$ (tách thành
  bị chặn $\alpha_i = C$ và tự do $0 < \alpha_i < C$), độ rộng lề
  $2/\left\lVert \boldsymbol{w} \right\rVert$ với
  $\left\lVert \boldsymbol{w} \right\rVert^2 = \boldsymbol{\alpha}^{\top}\mathbf{Q}\boldsymbol{\alpha}$,
  sai số huấn luyện;

- sai số kiểm định chéo 5-fold (bộ chuẩn hóa nằm trong pipeline, fit lại
  ở mỗi fold);

- sai số bỏ-một (LOO, $n$ lần huấn luyện) để đối chiếu với cận
  $n_{\mathrm{SV}}/n$ của Định lý 2.16.

*Kiểm định chéo lồng nhau*: vòng ngoài 5-fold dùng để ước lượng sai số
kiểm tra; trong mỗi fold ngoài, vòng trong 5-fold tìm $(C, \gamma)$ tốt
nhất trên phần huấn luyện. Như vậy dữ liệu dùng để chọn siêu tham số
không bao giờ được dùng để chấm điểm. Ngoài ra, hai trường hợp lề cứng
($C = 10^6$, không $\alpha_i$ nào chạm $C$, sai số huấn luyện $0$) đúng
giả thiết của Định lý 2.16: dữ liệu *blobs* khả tách tuyến tính
($n = 100$, hàm nhân tuyến tính) và moons với hàm nhân Gauss
$\gamma = 3$. Toàn bộ thí nghiệm (khoảng $2{,}5 \times 10^4$ lần huấn
luyện, khoảng 5 phút khi chạy song song) nằm trong
`experiments/c4_C_gamma.py`; kết quả chi tiết ở
`experiments/c4_grid_results.csv`.

![](figures/C4_heatmap.png)

**Hình 3:** Sai số kiểm định chéo vòng trong (%), trung bình trên 5 fold
ngoài. Ô viền đậm là cấu hình có sai số trung bình nhỏ nhất. Dòng thứ
hai của tiêu đề là sai số kiểm tra của cả quy trình lồng nhau (trung
bình $\pm$ độ lệch chuẩn trên 5 fold ngoài).

#### Kiểm định chéo lồng nhau (Hình 3).

Sai số kiểm tra ước lượng là $7{,}0 \pm 1{,}1\%$ trên moons và
$1{,}9 \pm 1{,}0\%$ trên breast cancer. Vùng tốt của hai bộ dữ liệu khác
nhau rõ rệt: moons cần $\gamma \approx 1$ (biên cong theo hình trăng
khuyết), còn breast cancer cần $\gamma \in [10^{-3}, 10^{-2}]$ (gần
tuyến tính trong 30 chiều). Vòng trong chọn $(C, \gamma) = (1, 1)$ hai
lần, $(10, 1)$ hai lần và $(10^3, 10^{-1})$ một lần trên moons;
$(10, 10^{-2})$ ba lần và $(10^2, 10^{-3})$ hai lần trên breast cancer.
Lựa chọn thay đổi giữa các fold nhưng luôn nằm trên một "thung lũng" sai
số thấp chạy chéo trong mặt phẳng $(C, \gamma)$: $C$ lớn bù cho $\gamma$
nhỏ và ngược lại, vì cả hai cùng điều khiển độ phức tạp của biên. Hai
góc của heatmap ứng với hai kiểu thất bại:

- *Thiếu khớp* ($\gamma$ nhỏ, hoặc $C$ rất nhỏ): hàm nhân gần như tuyến
  tính hoặc chính quy hóa quá mạnh; trên moons sai số dừng ở khoảng
  $16{,}5$--$17{,}5\%$, ngang SVM tuyến tính (CV $17{,}5\%$ với
  $C = 1$).

- *Quá khớp* ($\gamma \ge 1$ trên breast cancer): với 30 chiều đã chuẩn
  hóa, trung vị của
  $\left\lVert \boldsymbol{x}_i - \boldsymbol{x}_j \right\rVert^2$ là
  khoảng $41$, nên với $\gamma = 1$ phần lớn
  $k(\boldsymbol{x}_i, \boldsymbol{x}_j) \approx e^{-41} \approx 10^{-18}$
  khi $i \ne j$; ma trận Gram gần bằng $\mathbf{I}$, mỗi điểm thành một
  "hòn đảo" riêng. Sai số huấn luyện về $0$ (khi $C \ge 1$) nhưng sai số
  CV bằng $37{,}3\%$, đúng bằng việc đoán mọi mẫu là lớp đa số.

![](figures/C4_sv_margin.png)

**Hình 4:** Theo $C$ (trục log): (a) tỉ lệ vector hỗ trợ, (b) độ rộng lề
$2/\left\lVert \boldsymbol{w} \right\rVert$ trong không gian đặc trưng
(trục log), (c) sai số huấn luyện và CV tại $\gamma$ được vòng trong
chọn nhiều nhất.

#### Ảnh hưởng của $C$ (Hình 4).

Trên cả hai bộ dữ liệu và với mọi $\gamma$ trong lưới, cả độ rộng lề và
số vector hỗ trợ đều *không tăng* khi $C$ tăng. Điều này khớp với dạng
hinge của Mệnh đề 2.7: $C = 1/(\lambda n)$ lớn nghĩa là chính quy hóa
$\frac\lambda2\left\lVert \boldsymbol{w} \right\rVert^2$ yếu, phạt vi
phạm lề mạnh, nên lề hẹp lại và ít điểm nằm trong lề.

- Khi $C$ rất nhỏ, mọi $\alpha_i$ bị chặn tại $C$ ($n_{\mathrm{SV}}= n$
  trên moons với $C = 10^{-2}$). Khi đó
  $\boldsymbol{w}= C\sum_i y_i\phi(\boldsymbol{x}_i)$ tỉ lệ thuận với
  $C$, nên độ rộng lề tỉ lệ nghịch với $C$: với $\gamma = 10^{-3}$ trên
  moons, độ rộng là $25{,}1 \to 2{,}51 \to 0{,}251$ khi $C$ tăng $10$
  lần mỗi bước.

- Khi $C$ tăng, các vector hỗ trợ chuyển từ bị chặn sang tự do (nằm đúng
  trên biên lề) và số lượng giảm: trên moons với $\gamma = 1$,
  $n_{\mathrm{SV}}$ giảm từ $200$ xuống $38$.

- Tại $\gamma$ được chọn (Hình 4c), sai số huấn luyện giảm đơn điệu theo
  $C$, còn sai số CV có dạng chữ U: trên moons ($\gamma = 1$) nhỏ nhất
  $6{,}5\%$ tại $C = 1$ rồi tăng lên $10\%$ tại $C = 10^3$. Khoảng cách
  giữa hai đường là dấu hiệu quá khớp.

![](figures/C4_boundaries.png)

**Hình 5:** Biên quyết định trên moons (đặc trưng đã chuẩn hóa) cho
$C \in \{10^{-1}, 1, 10^2\}$ (hàng) và $\gamma \in \{10^{-1}, 1, 10\}$
(cột). Đường liền: $f = 0$; nét đứt: biên lề $f = \pm 1$; vòng tròn đen:
vector hỗ trợ.

#### Ảnh hưởng của $\gamma$ (Hình 5).

$\gamma$ là nghịch đảo bình phương "bán kính ảnh hưởng" của mỗi vector
hỗ trợ. Với $\gamma = 10^{-1}$ biên gần như một đường cong bậc thấp và
không ôm được hai hình trăng khuyết. Với $\gamma = 1$ biên bám đúng hình
dạng dữ liệu (cấu hình $C = 1$, $\gamma = 1$ ở ô viền đậm của Hình 3: CV
$6{,}5\%$, $60$ vector hỗ trợ). Với $\gamma = 10$ mỗi vector hỗ trợ chỉ
ảnh hưởng một vùng nhỏ, biên quấn quanh từng cụm điểm; khi kết hợp
$C = 10^2$, sai số huấn luyện chỉ $0{,}5\%$ nhưng CV tăng lên
$11{,}5\%$. Số vector hỗ trợ cũng tăng trở lại khi $\gamma$ lớn (ví dụ
$91$ so với $40$ ở $C = 10^2$), vì một điểm chỉ "được che" bởi các điểm
rất gần nó.

![](figures/C4_loo_bound.png)

**Hình 6:** Sai số bỏ-một so với tỉ lệ vector hỗ trợ cho 30 cấu hình mỗi
bộ dữ liệu và hai trường hợp lề cứng. Định lý 2.16 khẳng định mọi điểm
nằm dưới đường chéo.

**Bảng 4:** Một số cấu hình tiêu biểu: sai số (%) và cận
$n_{\mathrm{SV}}/n$ của Định lý 2.16

| Dữ liệu | Cấu hình | $C$ | $\gamma$ | Huấn luyện | CV | LOO | $n_{\mathrm{SV}}/n$ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| moons | ô viền đậm | $1$ | $1$ | $6{,}0$ | $6{,}5$ | $7{,}5$ | $30{,}0$ |
| moons | thiếu khớp | $10^3$ | $10^{-3}$ | $17{,}0$ | $17{,}0$ | $17{,}0$ | $35{,}0$ |
| moons | quá khớp | $10^3$ | $10$ | $0{,}0$ | $11{,}0$ | $11{,}0$ | $43{,}5$ |
| moons | mọi $\alpha_i = C$ | $10^{-2}$ | $10^{-3}$ | $16{,}5$ | $17{,}5$ | $100{,}0$ | $100{,}0$ |
| moons | lề cứng | $10^6$ | $3$ | $0{,}0$ | -- | $13{,}5$ | $18{,}0$ |
| blobs | lề cứng, tuyến tính | $10^6$ | -- | $0{,}0$ | -- | $0{,}0$ | $2{,}0$ |
| cancer | ô viền đậm | $10$ | $10^{-2}$ | $1{,}2$ | $2{,}1$ | $2{,}1$ | $11{,}2$ |
| cancer | chọn ở 2/5 fold | $10^2$ | $10^{-3}$ | $1{,}4$ | $1{,}9$ | $2{,}3$ | $9{,}1$ |
| cancer | quá khớp | $10$ | $1$ | $0{,}0$ | $36{,}9$ | $36{,}2$ | $99{,}8$ |

#### Đối chiếu với cận của B6 (Hình 6, Bảng 4).

Cận $\text{LOO} \le n_{\mathrm{SV}}/n$ đúng ở *cả* $62$ cấu hình, gồm
hai trường hợp lề cứng (đúng giả thiết của Định lý 2.16) và $60$ cấu
hình lề mềm (Nhận xét 2.17). Một số quan sát:

- Cận thường lỏng: trung vị của tỉ số $\text{LOO}/(n_{\mathrm{SV}}/n)$
  là $0{,}37$ trên moons và $0{,}36$ trên breast cancer, vì phần lớn
  vector hỗ trợ (dù có $\alpha_i > 0$) vẫn được dự đoán đúng khi bị bỏ
  ra. Cận có ích nhất khi mô hình thưa: $n_{\mathrm{SV}}/n$ nhỏ thì
  khoảng cách tuyệt đối tới LOO cũng nhỏ (blobs: cận $2\%$, LOO $0\%$;
  moons lề cứng: cận $18\%$, LOO $13{,}5\%$).

- Các cấu hình trong vùng sai số thấp đều khá thưa ($n_{\mathrm{SV}}/n$
  từ $21{,}5\%$ đến $30\%$ với CV $\le 7\%$ trên moons; từ $7\%$ đến
  $20\%$ với CV $\le 3\%$ trên breast cancer), phù hợp với trực giác "mô
  hình thưa tổng quát hóa tốt" (Nhận xét 2.17). Tuy nhiên chỉ dùng
  $n_{\mathrm{SV}}/n$ để chọn siêu tham số sẽ sai: trên moons, các cấu
  hình thiếu khớp ($\gamma$ nhỏ, $C$ lớn) có
  $n_{\mathrm{SV}}/n \approx 35\%$ nhưng sai số $17\%$.

- Sáu cấu hình moons (mọi $\gamma$ với $C = 10^{-2}$, và $C = 10^{-1}$,
  $\gamma = 10^{-3}$) cho LOO $= 100\%$, chạm đúng cận (một điểm duy
  nhất ở góc trên phải của Hình 6). Ở đây mọi $\alpha_i = C$, không có
  vector hỗ trợ tự do nên $b$ được đặt giữa khoảng KKT cho phép, và $f$
  gần như chỉ còn là hằng số $b$. Moons có đúng $100$ mẫu mỗi lớp; bỏ
  một mẫu của lớp nào thì lớp kia thành đa số, $b$ nghiêng về lớp kia và
  mẫu vừa bỏ luôn bị dự đoán sai. Đây là lý do LOO lệch xa CV (chẳng hạn
  $100\%$ so với $17{,}5\%$): cả $9$ cấu hình có LOO lệch CV hơn $5$
  điểm phần trăm đều là cấu hình moons không có vector hỗ trợ tự do,
  đúng tình huống mà Nhận xét 2.17 loại trừ.

## 4.5 C5. Thời gian huấn luyện: SMO và hạ tọa độ đối ngẫu

#### Thiết lập thí nghiệm.

Để so sánh khả năng mở rộng của SMO (Mục 3.1) và hạ tọa độ đối ngẫu DCD
(Mục 3.2) với hàm nhân tuyến tính, chúng tôi sinh dữ liệu tổng hợp
$d = 20$ chiều có nhiễu biên kiểm soát
($\mathbf{X} \sim \mathcal{N}(\boldsymbol{0}, \mathbf{I}_d)$, nhãn
$y_i = \mathop{\mathrm{sign}}(\boldsymbol{w}_\star^{\top}\boldsymbol{x}_i + \epsilon_i)$
với $\epsilon_i \sim \mathcal{N}(0, 0.35^2)$) ở năm mức kích thước mẫu
$n \in \{10^3, 3\cdot 10^3, 10^4, 3\cdot 10^4, 10^5\}$. Cả hai thuật
toán dùng chung $C = 1.0$, $\mathrm{tol} = 10^{-2}$, chạy lặp 3 lần độc
lập lấy trung bình $\pm$ độ lệch chuẩn trên cùng môi trường CPU (Google
Colab), với giới hạn thời gian $300\text{s}$ mỗi lần chạy. Tại
$n = 10^5$, lưu ma trận Gram đầy đủ cần tới $\approx 80\text{ GB}$ bộ
nhớ, do đó SMO được cấu hình tính hai cột hàm nhân động
($\mathbf{X}\boldsymbol{x}_i, \mathbf{X}\boldsymbol{x}_j$) ở mỗi vòng
lặp; DCD dùng tăng tốc Numba JIT kết hợp thu gọn tập hoạt động.

**Bảng 5:** Thời gian huấn luyện trung bình ($\pm$ độ lệch chuẩn qua 3
lần chạy), số bước lặp và hàm mục tiêu đối ngẫu $D(\boldsymbol{\alpha})$
của SMO tuyến tính và DCD ($d = 20$, $C = 1.0$,
$\mathrm{tol} = 10^{-2}$, giới hạn $300\text{s}$).

| $n$ | SMO tuyến tính (tính cột động): Thời gian (s) | SMO tuyến tính (tính cột động): Số vòng lặp | SMO tuyến tính (tính cột động): $D(\boldsymbol{\alpha})$ | DCD (Hsieh et al. 2008): Thời gian (s) | DCD (Hsieh et al. 2008): Số epoch | DCD (Hsieh et al. 2008): $D(\boldsymbol{\alpha})$ |
|---:|---:|:--:|---:|:--:|---:|:--:|
| $1\,000$ | $0.929 \pm 0.049$ | $14\,254$ | $279.48$ | $0.422 \pm 0.019$ | $1\,000$ | $279.50$ |
| $3\,000$ | $3.405 \pm 0.821$ | $21\,945$ | $787.19$ | $0.298 \pm 0.011$ | $1\,000$ | $787.18$ |
| $10\,000$ | $27.592 \pm 0.170$ | $64\,230$ | $2\,412.02$ | $0.323 \pm 0.006$ | $1\,000$ | $2\,412.00$ |
| $30\,000$ | $> 300\text{s}$ (quá hạn) | --- | --- | $0.428 \pm 0.014$ | $1\,000$ | $7\,451.38$ |
| $100\,000$ | $> 300\text{s}$ (bỏ qua) | --- | --- | $1.067 \pm 0.020$ | $1\,000$ | $25\,560.71$ |

![](figures/C5_timing.png)

**Hình 7:** Đồ thị log-log thời gian huấn luyện theo số mẫu $n$ của SMO
tuyến tính và DCD ($d=20$), kèm hai đường độ dốc tham chiếu $O(n)$ và
$O(n^2)$.

#### Phân tích kết quả.

Bảng 5 và Hình 7 cho thấy sự phân tách rõ rệt về độ phức tạp giữa hai
thuật toán:

- **Độ chính xác nghiệm tương đương:** Ở mọi mốc kích thước mà cả hai
  cùng hội tụ ($n \le 10^4$), giá trị hàm mục tiêu đối ngẫu
  $D(\boldsymbol{\alpha})$ khớp nhau sát sao (ví dụ tại $n = 10^4$:
  $2412.02$ so với $2412.00$).

- **Tốc độ mở rộng:** Mỗi vòng lặp SMO cần tính 2 cột
  $\mathbf{X}\boldsymbol{x}_i$ và cập nhật toàn bộ gradient
  $\boldsymbol{G}$ với chi phí $O(nd)$, trong khi số vòng lặp cần thiết
  tăng nhanh theo $n$ (từ $14\,254$ vòng tại $n=10^3$ lên $64\,230$ vòng
  tại $n=10^4$). Do đó tổng thời gian của SMO tăng siêu tuyến tính gần
  độ dốc $O(n^2)$: từ $0.929\text{s}$ lên $27.592\text{s}$ tại $n=10^4$
  và vượt ngưỡng $300\text{s}$ từ $n = 3\cdot 10^4$.

- **Ưu thế của DCD cho SVM tuyến tính cỡ lớn:** Nhờ lưu trực tiếp
  $\tilde{\boldsymbol{w}}$ và chỉ cập nhật $O(d)$ cho mỗi tọa độ kết hợp
  thu gọn tập hoạt động, DCD nhanh hơn SMO khoảng $85$ lần tại $n=10^4$
  ($0.323\text{s}$ so với $27.592\text{s}$) và giải xong bài toán
  $n = 10^5$ chỉ trong $1.067\text{s}$. Lưu ý mốc $n = 10^3$ của DCD
  ($0.422\text{s}$) cao hơn nhẹ so với $n = 3\cdot 10^3$
  ($0.298\text{s}$) do chi phí nạp bộ nhớ đệm JIT của Numba ở tiến trình
  con đầu tiên ($\approx 0.25\text{s}$); từ $n \ge 3\cdot 10^3$ trở đi,
  thời gian của DCD tăng gần tuyến tính theo $O(n)$ đúng như lý thuyết
  của Hsieh et al. (2008).

# 5 Ứng dụng thực tế: Phân loại 5 giống gạo Việt Nam

## 5.1 Thu thập dữ liệu và tiền xử lý

Tập dữ liệu gồm 5 giống gạo phổ biến tại Việt Nam: Bắc Hương
(`BacHuong`), Tám Hải Hậu (`HaiHau`), Nếp (`Nep`), `ST21` và `ST25`. Ảnh
được chụp trên nền đen mờ kèm thước chia milimét (tỉ lệ hiệu chuẩn
$1/13 \approx 0{,}076923\text{ mm/pixel}$) qua 3 phiên chụp độc lập
(`s1`, `s2`, `s3`) nhằm kiểm soát sự biến thiên ánh sáng.

Quy trình tách hạt tự động (`rice/segment.py`) gồm: chuyển ảnh xám, làm
mờ Gauss, phân ngưỡng Otsu kết hợp phép toán hình thái (opening,
closing, lấp lỗ), sau đó tách cục bộ các cụm hạt dính bằng biến đổi
khoảng cách và thuật toán watershed. Các hạt chạm mép ảnh, hạt gãy/vỡ và
cụm hạt dính không tách được bị loại theo ngưỡng diện tích và độ đặc
(*solidity*). Tổng cộng thu được **7.871 hạt sạch**: `BacHuong` (1.762),
`HaiHau` (1.588), `Nep` (1.645), `ST21` (1.524) và `ST25` (1.352).

## 5.2 Trích chọn đặc trưng và phân tích khám phá (EDA)

Mỗi hạt gạo được biểu diễn bằng 37 đặc trưng thuộc 3 nhóm:

- **Hình thái (7 đặc trưng):** Diện tích ($\text{mm}^2$), chu vi
  ($\text{mm}$), trục lớn ($\text{mm}$), trục nhỏ ($\text{mm}$), tỉ lệ
  dài/rộng, độ tròn và độ đặc.

- **Màu sắc (18 đặc trưng):** Trung bình và độ lệch chuẩn của 3 kênh
  trên các không gian màu RGB, HSV và LAB, chỉ tính bên trong mặt nạ
  (`mask`) của hạt.

- **Kết cấu bề mặt (12 đặc trưng):** Ma trận đồng xuất hiện mức xám
  (GLCM) tại khoảng cách $d \in \{1, 2\}$, lấy trung bình trên 4 hướng
  $\{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ với 6 chỉ số: *contrast*,
  *dissimilarity*, *homogeneity*, *energy*, *correlation* và *ASM*.

![image](figures/eda_boxplots.png) ![image](figures/eda_pca_2d.png)

**Hình 8:** Phân bố đặc trưng hình thái theo giống (trái) và phép chiếu
PCA 2D trên 37 đặc trưng (phải).

Hình 8 cho thấy hạt `Nep` khác biệt rõ rệt về hình thái với trục lớn
ngắn nhất ($\approx 5{,}3\text{ mm}$), trục nhỏ rộng nhất
($\approx 2{,}85\text{ mm}$) và tỉ lệ dài/rộng thấp nhất
($\approx 1{,}85$). Ngược lại, `ST25` dài và thon nhất
($\approx 7{,}5\text{ mm}$, tỉ lệ dài/rộng $\approx 3{,}55$), kế tiếp là
`ST21`. Hai thành phần chính đầu tiên của PCA giải thích $49{,}8\%$ tổng
phương sai ($31{,}4\%$ và $18{,}4\%$): `Nep` và `ST25` tách về hai phía,
trong khi `BacHuong`, `HaiHau` và `ST21` giao thoa mạnh ở vùng trung
tâm.

## 5.3 Thiết kế thực nghiệm và kết quả so sánh

Các mô hình SVM được huấn luyện hoàn toàn bằng thư viện tự cài đặt
`svmlib` theo chiến lược đa lớp One-vs-One (`LinearSVMDCD` cho kernel
tuyến tính, `SVC` dùng SMO cho kernel Polynomial và RBF), so sánh với
$k$-NN và Logistic Regression. Toàn bộ mô hình đặt trong
`Pipeline(StandardScaler, Model)` và đánh giá bằng kiểm định chéo lồng
nhau theo phiên (*Leave-One-Group-Out* ở vòng ngoài với
`groups=session`, `GroupKFold` ở vòng trong tối ưu theo Macro-F1).

**Bảng 6:** So sánh hiệu năng các mô hình trên đánh giá chéo theo phiên
(LOGO CV).

| **Mô hình** | **Accuracy (Mean $\pm$ Std)** | **Macro-F1 (Mean $\pm$ Std)** |
|:---|:--:|:--:|
| **SVM Linear (`svmlib` DCD)** | $\mathbf{0{,}7464 \pm 0{,}0180}$ | $\mathbf{0{,}7423 \pm 0{,}0185}$ |
| Logistic Regression | $0{,}7393 \pm 0{,}0226$ | $0{,}7362 \pm 0{,}0240$ |
| SVM Poly (`svmlib` SMO) | $0{,}7199 \pm 0{,}0107$ | $0{,}7112 \pm 0{,}0092$ |
| SVM RBF (`svmlib` SMO) | $0{,}7148 \pm 0{,}0117$ | $0{,}7039 \pm 0{,}0100$ |
| $k$-NN ($k \in \{1,3,\dots,21\}$) | $0{,}6288 \pm 0{,}0082$ | $0{,}6141 \pm 0{,}0059$ |

**SVM Linear (`svmlib`)** đạt kết quả cao nhất ($74{,}64\%$ Accuracy,
$74{,}23\%$ Macro-F1) và ổn định hơn Logistic Regression ($\pm 0{,}0180$
so với $\pm 0{,}0226$). Khi đánh giá sang phiên chụp mới có sai lệch nhẹ
về ánh sáng, mô hình biên rộng tuyến tính tổng quát hóa tốt hơn các
kernel phi tuyến (Polynomial, RBF) và vượt xa $k$-NN ($62{,}88\%$).

**Bảng 7:** Khảo sát đóng góp từng nhóm đặc trưng (Ablation Study) với
SVM Linear (`svmlib`).

| **Tập đặc trưng** | **Số chiều** | **Accuracy** | **Macro-F1** |
|:---|:--:|:--:|:--:|
| Morphology | 7 | $0{,}6174 \pm 0{,}0109$ | $0{,}6094 \pm 0{,}0058$ |
| Color | 18 | $0{,}5951 \pm 0{,}0119$ | $0{,}5849 \pm 0{,}0110$ |
| GLCM | 12 | $0{,}5444 \pm 0{,}0236$ | $0{,}5375 \pm 0{,}0243$ |
| Morph + Color | 25 | $0{,}6857 \pm 0{,}0058$ | $0{,}6785 \pm 0{,}0038$ |
| Morph + GLCM | 19 | $0{,}6461 \pm 0{,}0316$ | $0{,}6443 \pm 0{,}0316$ |
| Color + GLCM | 30 | $0{,}6798 \pm 0{,}0252$ | $0{,}6733 \pm 0{,}0252$ |
| **Tất cả (All)** | **37** | $\mathbf{0{,}7464 \pm 0{,}0180}$ | $\mathbf{0{,}7423 \pm 0{,}0185}$ |

Kết quả Ablation khẳng định cả 3 nhóm đặc trưng đều bổ trợ thực sự cho
nhau: riêng 7 đặc trưng hình thái quy đổi sang milimét đã đạt
$61{,}74\%$ với độ ổn định cao ($\pm 0{,}0109$), ghép đôi nâng lên
$64{,}61\%$--$68{,}57\%$, và kết hợp đầy đủ 37 đặc trưng tăng thêm
$+6{,}07\%$ so với cặp tốt nhất (`Morph+Color`).

## 5.4 Hiệu chuẩn xác suất Platt và phân tích lỗi

Áp dụng hiệu chuẩn xác suất Platt kết hợp ghép cặp đa lớp (*pairwise
coupling*) của `svmlib` cho `SVM_Linear` thu được **Multiclass Brier
Score = $0{,}3541$**. Bảng 8 cho thấy hiệu quả rõ rệt khi từ chối phân
loại các hạt có độ tin cậy thấp.

**Bảng 8:** Độ chính xác và tỉ lệ bao phủ theo ngưỡng xác suất Platt
(`SVM_Linear`).

| **Ngưỡng tin cậy** | **Tỉ lệ giữ lại (Coverage)** | **Độ chính xác (Accuracy)** | **Số hạt giữ lại** |
|:--:|:--:|:--:|:--:|
| $0{,}0$ | $100{,}00\%$ | $74{,}55\%$ | 7.871 |
| $0{,}5$ | $90{,}61\%$ | $77{,}83\%$ | 7.132 |
| $0{,}6$ | $77{,}44\%$ | $81{,}59\%$ | 6.095 |
| $0{,}7$ | $63{,}68\%$ | $85{,}93\%$ | 5.012 |
| $0{,}8$ | $50{,}32\%$ | $89{,}09\%$ | 3.961 |

![](figures/confusion_matrix.png)

**Hình 9:** Ma trận nhầm lẫn của SVM Linear (`svmlib`) trên kiểm định
chéo theo phiên (LOGO CV).

Từ Hình 9, giống `Nep` đạt độ nhạy $98{,}1\%$ ($1.614/1.645$ hạt), không
nhầm hạt nào sang `ST25`. Sai số tập trung chủ yếu ở hai cặp giống cùng
họ có hình thái và màu sắc gần giống nhau: `BacHuong` $\leftrightarrow$
`HaiHau` (690 lỗi: 302 và 388, cùng nhóm gạo tẻ thơm miền Bắc) và `ST21`
$\leftrightarrow$ `ST25` (650 lỗi: 358 và 292, cùng nhóm gạo thơm hạt
dài Sóc Trăng).

**Hạn chế và hướng triển khai thực tế:** Phân loại từng hạt đơn lẻ qua
ảnh RGB điện thoại vẫn chịu giới hạn tự nhiên giữa các giống cùng nhóm
di truyền và độ nhạy với ánh sáng. Trong ứng dụng kiểm định lô hàng thực
tế, nên kết hợp: (1) lọc ngưỡng xác suất Platt ($\ge 0{,}70$--$0{,}80$)
để loại các hạt ở vùng ranh giới mơ hồ, nâng độ chính xác cấp hạt lên
$85{,}93\%$--$89{,}09\%$, và (2) biểu quyết đa số (*majority voting*)
trên 50--100 hạt lấy mẫu từ cùng một bao gạo để đạt độ tin cậy phân loại
cấp lô gần như tuyệt đối.

# 6 Kết luận

Báo cáo đã đi trọn chuỗi từ cơ sở lý thuyết của SVM và phương pháp hàm
nhân, qua cài đặt từ đầu, tới thực nghiệm và ứng dụng. Các kết quả chính
theo từng phần như sau.

#### Lý thuyết (Phần B).

Mục 2 chứng minh đầy đủ sáu kết quả nền tảng. Bài toán cực đại lề tương
đương quy hoạch toàn phương lồi
$\min \frac12\left\lVert \boldsymbol{w} \right\rVert^2$ và có nghiệm duy
nhất; bài toán đối ngẫu của SVM lề mềm chỉ phụ thuộc dữ liệu qua hàm
nhân, và điều kiện KKT phân loại mỗi mẫu thành ngoài lề, trên lề hoặc vi
phạm lề; SVM lề mềm chính là cực tiểu hóa rủi ro hinge có chính quy hóa
với $C = 1/(\lambda n)$; định lý biểu diễn giải thích vì sao nghiệm chỉ
cần $n$ hệ số; tổng, tích, giới hạn và hàm mũ của hàm nhân xác định
dương vẫn xác định dương, kéo theo tính hợp lệ của hàm nhân Gauss; và tỉ
lệ vector hỗ trợ chặn trên sai số bỏ-một. Trong quá trình chứng minh,
hai giả thiết ngầm của đề bài được nêu rõ: mỗi lớp có ít nhất một mẫu
(B1, B6) và giá trị tối ưu hữu hạn (B4).

#### Cài đặt (Phần A).

Thư viện `svmlib` cài đặt từ đầu SMO với chiến lược chọn cặp vi phạm KKT
lớn nhất, hạ tọa độ đối ngẫu có thu gọn tập hoạt động cho SVM tuyến
tính, hồi quy Ridge hàm nhân giải bằng phân rã Cholesky, mở rộng đa lớp
OvO/OvR và Platt scaling với ghép cặp xác suất. Bộ $48$ ca kiểm thử đối
chiếu với LIBSVM đều đạt: trên $36$ cấu hình nhị phân, sai lệch tương
đối của hàm mục tiêu đối ngẫu không quá $7{,}69 \times 10^{-12}$,
$\left\lvert \Delta b \right\rvert \le 4{,}96 \times 10^{-6}$, tập
vector hỗ trợ trùng hoàn toàn và dự đoán khớp $100\%$. Platt scaling
giảm Brier score trên moons từ $0{,}0789$ xuống $0{,}0514$.

#### Bài tập và thực nghiệm (Phần C).

Lời giải tay của C1 ($\boldsymbol{w}= (1, 1)$, $b = -1$,
$\boldsymbol{\alpha}= (\frac12, \frac12, 1)$, độ rộng lề $\sqrt2$) và C2
(siêu phẳng tách XOR trong không gian đặc trưng của hàm nhân đa thức bậc
hai, trùng với nghiệm lề cực đại $f(\boldsymbol{x}) = -x_1x_2$) được SMO
của nhóm và LIBSVM tìm lại chính xác. Khảo sát $C$ và $\gamma$ (C4) bằng
kiểm định chéo lồng nhau cho sai số kiểm tra $7{,}0 \pm 1{,}1\%$ trên
moons và $1{,}9 \pm 1{,}0\%$ trên breast cancer. Thực nghiệm xác nhận
các dự đoán của lý thuyết: khi $C$ tăng, độ rộng lề và số vector hỗ trợ
đều không tăng với mọi $\gamma$; $\gamma$ quá lớn dẫn tới ma trận Gram
gần đơn vị và mô hình chỉ ghi nhớ dữ liệu huấn luyện; và cận
$\text{LOO} \le n_{\mathrm{SV}}/n$ đúng ở cả $62$ cấu hình đã thử. Với
hàm nhân tuyến tính (C5), thời gian huấn luyện của SMO tăng từ $0{,}93$
s lên $27{,}6$ s khi $n$ tăng từ $10^3$ lên $10^4$ và vượt giới hạn
$300$ s từ $n = 3 \cdot 10^4$, trong khi hạ tọa độ đối ngẫu xử lý
$n = 10^5$ trong khoảng $1{,}1$ s.

#### Ứng dụng (Phần D).

Tập dữ liệu gồm $7.871$ hạt của $5$ giống (Bắc Hương, Tám Hải Hậu, Nếp,
ST21, ST25) qua $3$ phiên chụp, mỗi hạt mô tả bằng $37$ đặc trưng hình
thái, màu sắc và kết cấu. Khi đánh giá chéo theo phiên chụp, SVM tuyến
tính của `svmlib` cho kết quả tốt nhất (độ chính xác
$74{,}6 \pm 1{,}8\%$, Macro-F1 $74{,}2\%$), trên hồi quy logistic
($73{,}9\%$), SVM đa thức và Gauss ($72{,}0\%$ và $71{,}5\%$) và k-NN
($62{,}9\%$); bỏ bất kỳ nhóm đặc trưng nào cũng làm giảm độ chính xác.
Lỗi tập trung ở hai cặp giống gần nhau (Bắc Hương với Tám Hải Hậu, ST21
với ST25), trong khi Nếp được nhận đúng $98{,}1\%$. Với ngưỡng xác suất
Platt $0{,}8$, độ chính xác trên các hạt được giữ lại tăng lên
$89{,}1\%$ (giữ $50{,}3\%$ số hạt). Kết hợp từ chối các hạt mơ hồ với
biểu quyết trên nhiều hạt của cùng một bao là hướng khả thi để hỗ trợ
kiểm tra nhãn gạo đặc sản.

#### Hạn chế.

- Cận bỏ-một của B6 thường lỏng: trên các cấu hình đã thử, sai số bỏ-một
  thực tế chỉ bằng khoảng $0{,}36$--$0{,}37$ lần cận (trung vị). Với SVM
  lề mềm, cận chỉ được bảo đảm khi nghiệm có vector hỗ trợ tự do; khi
  mọi $\alpha_i = C$, sai số bỏ-một có thể lên tới $100\%$ dù sai số
  kiểm định chéo chỉ khoảng $17\%$.

- Khảo sát C4 dùng hai bộ dữ liệu chuẩn và lưới thô ($6 \times 5$ giá
  trị); chưa chạy trên đặc trưng hạt gạo của Phần D.

- Thí nghiệm C5 dùng giới hạn $300$ s cho SMO và tối đa $1.000$ epoch
  cho hạ tọa độ đối ngẫu, nên chưa có số đo SMO ở $n \ge 3 \cdot 10^4$.

- Độ chính xác cấp hạt của bài toán gạo dừng ở khoảng $75\%$ vì các
  giống cùng nhóm rất giống nhau về hình thái và màu sắc. Dữ liệu không
  ghi nhận thiết bị chụp, nên độ bền khi đổi thiết bị chưa được đánh
  giá.

#### Hướng phát triển.

- Thay cận $n_{\mathrm{SV}}/n$ bằng các cận chặt hơn nhưng vẫn tính được
  sau một lần huấn luyện, như cận span hoặc cận bán kính--lề, để dùng
  trực tiếp cho việc chọn siêu tham số.

- Lặp lại khảo sát C4 trên đặc trưng hạt gạo để xem vùng $(C, \gamma)$
  tốt có ổn định giữa các phiên chụp và thiết bị hay không.

- Dùng chiến lược chọn cặp bậc hai (Fan et al. 2005) và bộ nhớ đệm cột
  hàm nhân để giảm số vòng lặp của SMO trên dữ liệu lớn.

- Thu thập thêm ảnh trên nhiều thiết bị để đánh giá độ bền khi đổi thiết
  bị, và chuyển từ phân loại cấp hạt sang kiểm định cấp lô bằng biểu
  quyết trên nhiều hạt.

# A Phân công công việc

**Bảng 9:** Phân công công việc trong nhóm

| Thành viên       | Vai trò             | Phụ trách                        |
|:-----------------|:--------------------|:---------------------------------|
| Nguyễn Huy Hoàng | Lý thuyết + báo cáo | B1--B6, C1--C4, tổng hợp báo cáo |
| Nguyễn Quốc Kỳ   | Cài đặt thuật toán  | A1--A4, C5                       |
| Đỗ Hữu Hoài      | Ứng dụng            | D1--D5                           |

# Tài liệu tham khảo

Aronszajn, Nachman. 1950. "Theory of Reproducing Kernels." *Transactions
of the American Mathematical Society* 68 (3): 337--404.
<https://doi.org/10.1090/S0002-9947-1950-0051437-7>.

Boyd, Stephen, and Lieven Vandenberghe. 2004. *Convex Optimization*.
Cambridge University Press.

Chang, Chih-Chung, and Chih-Jen Lin. 2011. "LIBSVM: A Library for
Support Vector Machines." *ACM Transactions on Intelligent Systems and
Technology* 2 (3): 27:1--27.

Cortes, Corinna, and Vladimir Vapnik. 1995. "Support-Vector Networks."
*Machine Learning* 20 (3): 273--97.
<https://doi.org/10.1007/BF00994018>.

Fan, Rong-En, Pai-Hsuen Chen, and Chih-Jen Lin. 2005. "Working Set
Selection Using Second Order Information for Training Support Vector
Machines." *Journal of Machine Learning Research* 6 (63): 1889--918.

Hsieh, Cho-Jui, Kai-Wei Chang, Chih-Jen Lin, S. Sathiya Keerthi, and S.
Sundararajan. 2008. "A Dual Coordinate Descent Method for Large-Scale
Linear SVM." *Proceedings of the 25th International Conference on
Machine Learning (ICML)*, 408--15.
<https://doi.org/10.1145/1390156.1390208>.

Keerthi, S. Sathiya, Shirish K. Shevade, Chiranjib Bhattacharyya, and K.
R. K. Murthy. 2001. "Improvements to Platt's SMO Algorithm for SVM
Classifier Design." *Neural Computation* 13 (3): 637--49.
<https://doi.org/10.1162/089976601300014493>.

Lin, Hsuan-Tien, Chih-Jen Lin, and Ruby C. Weng. 2007. "A Note on
Platt's Probabilistic Outputs for Support Vector Machines." *Machine
Learning* 68 (3): 267--76. <https://doi.org/10.1007/s10994-007-5018-6>.

Pedregosa, Fabian et al. 2011. "Scikit-Learn: Machine Learning in
Python." *Journal of Machine Learning Research* 12 (85): 2825--30.

Platt, John C. 1998. *Sequential Minimal Optimization: A Fast Algorithm
for Training Support Vector Machines*. MSR-TR-98-14. Microsoft Research.

Platt, John C. 1999. "Probabilistic Outputs for Support Vector Machines
and Comparisons to Regularized Likelihood Methods." In *Advances in
Large Margin Classifiers*, edited by Alexander J. Smola, Peter Bartlett,
Bernhard Schölkopf, and Dale Schuurmans. MIT Press.

Schölkopf, Bernhard, Ralf Herbrich, and Alexander J. Smola. 2001. "A
Generalized Representer Theorem." *Computational Learning Theory (COLT
2001)*, Lecture notes in computer science, vol. 2111: 416--26.
<https://doi.org/10.1007/3-540-44581-1_27>.

Schölkopf, Bernhard, and Alexander J. Smola. 2002. *Learning with
Kernels: Support Vector Machines, Regularization, Optimization, and
Beyond*. MIT Press.

Vapnik, Vladimir N. 1995. *The Nature of Statistical Learning Theory*.
Springer.

Wu, Ting-Fan, Chih-Jen Lin, and Ruby C. Weng. 2004. "Probability
Estimates for Multi-Class Classification by Pairwise Coupling." *Journal
of Machine Learning Research* 5: 975--1005.
