# Phân tích Thành phần Độc lập (ICA) — Bài toán Hai Micro

Chương trình minh họa thuật toán **Phân tích thành phần độc lập (Independent Component Analysis — ICA)** cho bài toán tách 2 tín hiệu nguồn độc lập từ 2 micro bị trộn lẫn, cài đặt theo **Mục 9.3**, giáo trình *Introduction to Scientific Computing* của Mark H. Holmes.

---

## 1. Mô tả bài toán

Cho 2 tín hiệu nguồn sóng sin độc lập rời rạc hóa trên đoạn $t \in [0, 10]$ với $n = 6000$ mẫu:

$$
s_1(t) = \sin(\pi t), \qquad s_2(t) = \sin(1.7\pi t - 5)
$$

Hai nguồn được thu qua 2 micro tạo thành 2 tín hiệu hỗn hợp $X = S A^T$:

$$
\begin{cases}
M_1 = 2 S_1 + S_2 \\
M_2 = 3 S_1 - 2 S_2
\end{cases}
\qquad \text{với ma trận trộn } A = \begin{bmatrix} 2 & 1 \\ 3 & -2 \end{bmatrix}
$$

Mục tiêu của ICA là chỉ từ dữ liệu quan sát $X = [M_1, M_2]$ (không biết trước $A$ và $S$), tìm ma trận tách trộn $W$ sao cho $\hat{S} = X W^T$ khôi phục lại 2 nguồn ban đầu (sai khác tối đa một phép hoán vị, đổi dấu và tỉ lệ biên độ).

---

## 2. Cấu trúc thư mục

```text
ICA/
├── ica_hai_micro.py                           # Mã nguồn chính (ICA 5 bước, đánh giá & vẽ hình)
├── README.md                                  # Tài liệu mô tả quy trình & kết quả
└── ket_qua_ica/
    ├── 01_tin_hieu_goc_hon_hop_tach.png       # Nguồn gốc, tín hiệu trộn tại 2 micro & kết quả tách ICA
    ├── 02_hinh_hoc_ICA.png                    # Minh họa hình học 4 giai đoạn của ICA
    ├── 03_ham_tuong_phan_K_theta.png          # Hàm tương phản độ nhọn K(θ) và 4 cực đại
    ├── 04_tap_du_lieu_rut_gon.png             # Thử nghiệm học W từ N điểm ngẫu nhiên
    ├── ket_qua_danh_gia.txt                   # Báo cáo số liệu đầu ra
    ├── song_s1.png                            # Dạng sóng nguồn s1(t)
    ├── song_s2.png                            # Dạng sóng nguồn s2(t)
    └── song_sin_s1_s2_roi_rac_hoa.png         # Minh họa rời rạc hóa 2 sóng sin nguồn
```

---

## 3. Cách chạy chương trình

Yêu cầu Python 3 cùng 2 thư viện `numpy` và `matplotlib`.

**Cách 1 — Chạy nhanh bằng `uv` (khuyến nghị):**

```bash
uv run --with numpy --with matplotlib python ica_hai_micro.py
```

**Cách 2 — Chạy trực tiếp bằng Python:**

```bash
pip install numpy matplotlib
python ica_hai_micro.py
```

Sau khi chạy xong, toàn bộ 4 biểu đồ PNG (`01`–`04`) và file số liệu `ket_qua_danh_gia.txt` được tự động lưu vào thư mục `ket_qua_ica/`.

---

## 4. Quy trình chạy thuật toán trong `ica_hai_micro.py`

Chương trình thực thi tuần tự theo 4 giai đoạn chính:

### Giai đoạn 1: Tạo nguồn và trộn tín hiệu
- `tao_nguon(n=6000)`: sinh trục thời gian $t \in [0, 10]$ và ma trận nguồn $S \in \mathbb{R}^{6000 \times 2}$.
- `tron_tin_hieu(S, A)`: nhân ma trận $X = S A^T$ để thu được tín hiệu hỗn hợp tại 2 micro.

### Giai đoạn 2: Thuật toán ICA gồm 5 bước (Mục 9.3.4)
Được cài đặt trong `lam_trang(X)`, `tim_goc_toi_uu(Y)` và `chay_ica(X)`:

1. **Bước 1 — Quy tâm (Centering):** trừ trung bình theo từng cột để dữ liệu có kỳ vọng bằng 0:

   $$
   X^* = X - \bar{X}
   $$

2. **Bước 2 — Phân tích SVD ma trận hiệp phương sai:** tính ma trận hiệp phương sai mẫu $2 \times 2$:

   $$
   B = \frac{1}{n} (X^*)^T X^* = Q D Q^T
   $$

   Chuẩn hóa sao cho $\det(Q) = +1$ để $Q$ là phép quay thuận.

3. **Bước 3 — Làm trắng (Whitening):** khử tương quan và đưa phương sai về 1:

   $$
   Y^* = X^* Q D^{-1/2}
   $$

   Về mặt hình học, bước này biến hình bình hành của dữ liệu trộn về lại hình vuông nhưng vẫn còn bị xoay nghiêng một góc chưa biết.

4. **Bước 4 — Tìm góc quay tối ưu $\theta^*$:** xoay $Y^*$ bằng ma trận quay $2 \times 2$:

   $$
   V(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
   $$

   và **cực đại hóa** hàm tương phản dựa trên độ nhọn (kurtosis) theo công thức (9.41)–(9.43):

   $$
   K(\theta) = |\kappa_1(\theta)| + |\kappa_2(\theta)|, \qquad \kappa_i(\theta) = \mathbb{E}\!\left[s_i(\theta)^4\right] - 3
   $$

   Do $K(\theta)$ tuần hoàn chu kỳ $\pi/2$, hàm `tim_goc_toi_uu` quét thô 180 điểm trên $[0, \pi/2)$ rồi quét mịn 201 điểm quanh đỉnh để tìm $\theta^*$.
   *(Lưu ý: bản in Mục 9.3.4 trong sách ghi nhầm là "cực tiểu hóa $K$", thực tế cần cực đại hóa $K(\theta)$ để tối đa hóa tính phi-Gauss.)*

5. **Bước 5 — Tách nguồn:** xây dựng ma trận tách trộn và khôi phục tín hiệu:

   $$
   W = V(\theta^*) D^{-1/2} Q^T, \qquad \hat{S} = X W^T
   $$

### Giai đoạn 3: Đánh giá độ chính xác bằng hệ số tương quan $|\rho|$
- `danh_gia_rho(S_that, S_uoc)`: chuẩn hóa nguồn thật và nguồn ước lượng về trung bình 0, độ lệch chuẩn 1; tự động ghép đúng thứ tự kênh và dấu để đối chiếu, rồi tính hệ số tương quan tuyệt đối $|\rho|$ cho từng nguồn và giá trị trung bình ($|\rho| \to 1$ chứng tỏ dạng sóng khôi phục gần như trùng khớp nguồn gốc).

### Giai đoạn 4: Thử nghiệm tập dữ liệu rút gọn (Hình 9.15)
- `thu_nghiem_so_mau`: thay vì dùng cả $6000$ điểm, chỉ chọn ngẫu nhiên $N$ điểm (với $N \in \{10, 15, 20, 30, 40, 60, 100, 200, 500, 1000, 3000, 6000\}$) để học ma trận $W$, sau đó áp dụng $W$ đó để tách toàn bộ $6000$ mẫu và đo $|\rho|$. Mỗi mức $N$ lặp 30 lần (với `SEED = 2026`) để lấy trung bình.

---

## 5. Kết quả thực nghiệm

### 5.1. Các thông số chính của ICA ($n = 6000$)

- Tương quan mẫu giữa hai nguồn gốc: $\rho(s_1, s_2) = -0.0646$
- Giá trị riêng ma trận hiệp phương sai: $D = \mathrm{diag}(7.6662,\; 1.5909)$
- Góc quay tối ưu: $\theta^* = 0.4366\text{ rad}$
- 4 cực đại tương đương của $K(\theta)$ trên $[0, 2\pi)$: `[0.437, 2.007, 3.578, 5.149]` rad (cách đều $\pi/2$)
- Ma trận tách trộn $W$:

```text
W = [[ 0.4302  0.1855]
     [-0.6161  0.4000]]
```

- Kiểm tra tích $W A$ (các phần tử ngoài đường chéo rất nhỏ so với đường chéo $\Rightarrow$ 2 nguồn đã được tách sạch):

```text
W @ A = [[ 1.4169  0.0593]
         [-0.0323 -1.4160]]
```

### 5.2. Độ chính xác khôi phục tín hiệu

| Chỉ số | Nguồn $S_1$ | Nguồn $S_2$ | Trung bình |
| :--- | :---: | :---: | :---: |
| Độ tương quan $\lvert \rho \rvert$ | **0.9991** | **0.9997** | **0.9994** |

### 5.3. Hình minh họa kết quả

#### (1) Nguồn gốc, tín hiệu trộn tại 2 micro và kết quả tách bằng ICA
![Tín hiệu gốc, hỗn hợp và tách bằng ICA](ket_qua_ica/01_tin_hieu_goc_hon_hop_tach.png)

#### (2) Trực quan hình học các bước của ICA
Từ hình vuông ban đầu (a) $\rightarrow$ biến dạng thành hình bình hành khi trộn qua 2 micro (b) $\rightarrow$ làm trắng đưa về hình vuông nhưng còn nghiêng (c) $\rightarrow$ xoay góc $\theta^* = 0.437\text{ rad}$ để căn thẳng lại các cạnh theo trục tọa độ (d):

![Minh họa hình học ICA](ket_qua_ica/02_hinh_hoc_ICA.png)

#### (3) Hàm tương phản độ nhọn $K(\theta)$
Hàm $K(\theta)$ tuần hoàn chu kỳ $\pi/2$, có 4 cực đại bằng nhau trên $[0, 2\pi)$ ứng với các phép đổi dấu và hoán vị hai nguồn:

![Hàm tương phản K(theta)](ket_qua_ica/03_ham_tuong_phan_K_theta.png)

#### (4) Thử nghiệm tập dữ liệu rút gọn (học $W$ từ $N$ điểm ngẫu nhiên)
![Tập dữ liệu rút gọn](ket_qua_ica/04_tap_du_lieu_rut_gon.png)

| Số điểm $N$ | $\theta^*$ trung bình (rad) | $\lvert \rho \rvert$ ICA trung bình |
| :---: | :---: | :---: |
| 10 | 0.4413 | 0.9371 |
| 15 | 0.4127 | 0.9762 |
| 20 | 0.3706 | 0.9860 |
| 30 | 0.4027 | 0.9832 |
| **40** | **0.4206** | **0.9957** |
| 60 | 0.4369 | 0.9963 |
| 100 | 0.4315 | 0.9976 |
| 200 | 0.4361 | 0.9990 |
| 500 | 0.4389 | 0.9991 |
| 1000 | 0.4342 | 0.9993 |
| 3000 | 0.4375 | 0.9994 |
| 6000 | 0.4366 | 0.9994 |

**Nhận xét:** Chỉ cần lấy ngẫu nhiên $N = 40$ điểm (đúng như gợi ý trong giáo trình) để ước lượng ma trận tách trộn $W$, ICA đã đạt độ tương quan trung bình $|\rho| = 0.9957$ trên toàn bộ $6000$ mẫu, và gần như bão hòa ở mức $0.999+$ từ $N \ge 200$.
