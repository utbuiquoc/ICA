"""
ica_hai_micro.py
================
Minh họa Phân tích thành phần độc lập (ICA) — Mục 9.3, giáo trình
Mark H. Holmes, "Introduction to Scientific Computing".

1. Tạo 2 nguồn độc lập: s1(t) = sin(pi t), s2(t) = sin(1.7 pi t - 5) trên [0, 10] (n = 6000).
2. Trộn qua 2 micro: M1 = 2 S1 + S2, M2 = 3 S1 - 2 S2  (ma trận trộn A = [[2, 1], [3, -2]]).
3. Khôi phục nguồn bằng ICA theo 5 bước (Mục 9.3.4):
      (1) Quy tâm:             X* = X - trung bình
      (2) SVD hiệp phương sai: (1/n) X*^T X* = Q D Q^T
      (3) Làm trắng:           Y* = X* Q D^(-1/2)
      (4) Xoay góc theta*:     cực đại hàm độ nhọn K(theta) = |k1| + |k2|
      (5) Tách nguồn:          W = V D^(-1/2) Q^T,  S_uoc = X W^T
4. Đánh giá độ chính xác tách nguồn của ICA bằng hệ số tương quan |rho| (gần 1 là giống nguồn gốc).
5. Tập dữ liệu rút gọn (Hình 9.15): chỉ lấy ngẫu nhiên N điểm để học W.

Cách chạy:
    uv run --with numpy --with matplotlib python ica_hai_micro.py
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Tham số bài toán & màu sắc vẽ hình
# ----------------------------------------------------------------------------
N_MAU = 6000  # Số mẫu
T_MAX = 10.0  # Trục thời gian
A_TRON = np.array([[2.0, 1.0],
                   [3.0, -2.0]])
SEED = 2026

XANH, CAM, TIM = "#257de0", "#f47230", "#6a4ce2"
XAM = "#8c8c8c"
CHU, CHU_PHU, LUOI = "#191919", "#666666", "#e8e8e8"


# ============================================================================
# 1. TẠO NGUỒN VÀ TRỘN TÍN HIỆU
# ============================================================================
def tao_nguon(n=N_MAU):
    """Tạo 2 nguồn sóng sin trên [0, 10] (Hình 9.8)."""
    t = np.linspace(0.0, T_MAX, n) # mảng gồm n điểm giá trị cách đều nhau trong khoảng [0, 10]
    S = np.column_stack([np.sin(np.pi * t),
                         np.sin(1.7 * np.pi * t - 5.0)]) # ma trận S chứa hai tín hiệu nguồn độc lập (sóng sin)
    return t, S


def tron_tin_hieu(S, A=A_TRON):
    """Trộn 2 nguồn qua 2 micro: X = S A^T (Hình 9.9)."""
    return S @ A.T


# ============================================================================
# 2. THUẬT TOÁN ICA (5 BƯỚC THEO MỤC 9.3.4)
# ============================================================================
def lam_trang(X):
    """Bước 1-3: quy tâm, phân tích SVD ma trận hiệp phương sai và làm trắng."""
    n = X.shape[0] # Lấy số hàng của cột 0 <=> số mẫu
    X_sao = X - X.mean(axis=0)            # Bước 1: quy tâm (trung bình = 0)
    B = (X_sao.T @ X_sao) / n             # Bước 2: ma trận hiệp phương sai 2x2
    Q, d, _ = np.linalg.svd(B)            #         phân tích SVD: B = Q D Q^T
    if np.linalg.det(Q) < 0:              #         chọn Q là phép quay thuận (det = +1)
        Q[:, -1] = -Q[:, -1]
    Y_sao = X_sao @ Q / np.sqrt(d)        # Bước 3: làm trắng Y* = X* Q D^(-1/2)
    return X_sao, Q, d, Y_sao


def ma_tran_quay(theta):
    """Ma trận quay 2D ngược chiều kim đồng hồ góc theta: V(theta)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]])


def ham_tuong_phan(Y, thetas):
    """Hàm tương phản độ nhọn K(theta) = |kappa_1| + |kappa_2| theo (9.41)-(9.43)."""
    thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
    y1, y2 = Y[:, [0]], Y[:, [1]]
    c, s = np.cos(thetas), np.sin(thetas)
    s1 = y1 * c - y2 * s
    s2 = y1 * s + y2 * c
    k1 = np.mean(s1 ** 4, axis=0) - 3.0
    k2 = np.mean(s2 ** 4, axis=0) - 3.0
    return np.abs(k1) + np.abs(k2)


def tim_goc_toi_uu(Y):
    """Bước 4: tìm góc theta trong [0, pi/2) làm CỰC ĐẠI K(theta).
    (Lưu ý: bản in Mục 9.3.4 ghi nhầm 'cực tiểu hóa K', thực tế là cực đại hóa K.)
    Do K tuần hoàn chu kỳ pi/2, ta quét thô trên [0, pi/2) rồi quét mịn quanh đỉnh.
    """
    luoi_tho = np.linspace(0.0, np.pi / 2, 180, endpoint=False)
    th0 = luoi_tho[int(np.argmax(ham_tuong_phan(Y, luoi_tho)))]
    buoc = luoi_tho[1] - luoi_tho[0]
    luoi_min = np.linspace(th0 - buoc, th0 + buoc, 201)
    theta = luoi_min[int(np.argmax(ham_tuong_phan(Y, luoi_min)))]
    return float(np.mod(theta, np.pi / 2))


def chay_ica(X):
    """Thực hiện trọn bộ 5 bước ICA và trả về kết quả."""
    _, Q, d, Y_sao = lam_trang(X)                  # Bước 1-3
    theta = tim_goc_toi_uu(Y_sao)                  # Bước 4
    V = ma_tran_quay(theta)
    W = V @ np.diag(1.0 / np.sqrt(d)) @ Q.T        # Bước 5: ma trận tách trộn W
    S_uoc = X @ W.T                                #         khôi phục nguồn S = X W^T
    return {"theta": theta, "W": W, "S": S_uoc, "Y_sao": Y_sao, "Q": Q, "d": d}


# ============================================================================
# 3. ĐÁNH GIÁ ĐỘ CHÍNH XÁC BẰNG HỆ SỐ TƯƠNG QUAN |rho|
# ============================================================================
def chuan_hoa(S):
    """Đưa mỗi cột về trung bình 0, độ lệch chuẩn 1 để so sánh dạng sóng."""
    return (S - S.mean(axis=0)) / S.std(axis=0)


def danh_gia_rho(S_that, S_uoc):
    """Tính |rho| giữa nguồn thật và nguồn tách được (tự ghép đúng thứ tự & dấu để đối chiếu)."""
    Z_that, Z_uoc = chuan_hoa(S_that), chuan_hoa(S_uoc)
    C = (Z_that.T @ Z_uoc) / len(Z_that)

    hv = [0, 1] if abs(C[0, 0]) + abs(C[1, 1]) >= abs(C[0, 1]) + abs(C[1, 0]) else [1, 0]
    dau = np.sign([C[0, hv[0]], C[1, hv[1]]])
    rho = np.abs([C[0, hv[0]], C[1, hv[1]]])
    S_khop = Z_uoc[:, hv] * dau
    return {"rho": rho, "rho_tb": float(rho.mean()), "S_khop": S_khop}


def thu_nghiem_so_mau(S, X, theta_ref, rng, so_lan=30):
    """Tập dữ liệu rút gọn (Hình 9.15): chỉ lấy ngẫu nhiên N điểm để tìm W, rồi đo |rho|."""
    ds_N = np.array([10, 15, 20, 30, 40, 60, 100, 200, 500, 1000, 3000, 6000])
    n = len(S)
    theta_tb, rho_ica = np.zeros(ds_N.size), np.zeros(ds_N.size)

    for i, N in enumerate(ds_N):
        ds_th, r_i = [], []
        for _ in range(so_lan):
            X_con = X[rng.choice(n, size=N, replace=False)]
            ica = chay_ica(X_con)
            # Đưa góc về nhánh gần theta_ref nhất (vì K tuần hoàn chu kỳ pi/2)
            th = ica["theta"] + np.round((theta_ref - ica["theta"]) / (np.pi / 2)) * (np.pi / 2)
            ds_th.append(th)
            r_i.append(danh_gia_rho(S, X @ ica["W"].T)["rho_tb"])
        theta_tb[i], rho_ica[i] = np.mean(ds_th), np.mean(r_i)

    return {"N": ds_N, "theta_tb": theta_tb, "rho_ica": rho_ica}


# ============================================================================
# 4. VẼ 4 HÌNH CHO SLIDE THUYẾT TRÌNH
# ============================================================================
def thiet_lap_kieu_ve():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 10.5,
        "axes.edgecolor": "#b5b5b5", "axes.labelcolor": CHU, "text.color": CHU,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": LUOI, "grid.linewidth": 0.8,
        "xtick.color": CHU_PHU, "ytick.color": CHU_PHU,
        "legend.frameon": False, "legend.fontsize": 9.5,
        "lines.linewidth": 1.8, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def ve_hinh_1_tin_hieu(t, S, X, dg_ica, theta, duong_dan):
    """Hình 1: Nguồn gốc, tín hiệu trộn tại 2 micro, và kết quả tách bằng ICA."""
    fig, axs = plt.subplots(3, 2, figsize=(13, 7.8), sharex=True)
    mau = [XANH, CAM]
    ten_nguon = [r"Nguồn $S_1$:  $s_1(t) = \sin(\pi t)$", r"Nguồn $S_2$:  $s_2(t) = \sin(1.7\pi t - 5)$"]
    ten_micro = [r"Micro $M_1 = 2S_1 + S_2$", r"Micro $M_2 = 3S_1 - 2S_2$"]
    Z = chuan_hoa(S)

    for j in range(2):
        axs[0, j].plot(t, S[:, j], color=mau[j])
        axs[0, j].set_title(ten_nguon[j])
        axs[1, j].plot(t, X[:, j], color=TIM)
        axs[1, j].set_title(ten_micro[j])
        ax = axs[2, j]
        ax.plot(t, Z[:, j], ls="--", color=XAM, lw=1.3)
        ax.plot(t, dg_ica["S_khop"][:, j], color=mau[j])
        ax.set_title(f"ICA: kênh ứng với $S_{j + 1}$   (|ρ| = {dg_ica['rho'][j]:.4f})")

    nhan = ["Nguồn gốc", "Hai micro\n(bị trộn)", "Tách bằng ICA\n(chuẩn hóa)"]
    for r in range(3):
        axs[r, 0].set_ylabel(nhan[r])
    for j in range(2):
        axs[2, j].set_xlabel("Thời gian t")

    chu_thich = [
        Line2D([], [], color=XANH, label="kênh ứng với $S_1$"),
        Line2D([], [], color=CAM, label="kênh ứng với $S_2$"),
        Line2D([], [], color=XAM, ls="--", label="nguồn gốc chuẩn hóa (đối chiếu)"),
    ]
    fig.legend(handles=chu_thich, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Tách hai nguồn từ hai micro bằng ICA  (n = {len(t)}, θ* = {theta:.3f} rad)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(duong_dan)
    plt.close(fig)


def ve_hinh_2_hinh_hoc(S, X, kq_ica, dg_ica, duong_dan):
    """Hình 2: 4 bước hình học trực quan của ICA từ nguồn gốc -> trộn -> làm trắng -> xoay."""
    fig, axs = plt.subplots(1, 4, figsize=(16.5, 4.3))
    kw = dict(s=2, alpha=0.35, linewidths=0, color=XAM)
    Z = chuan_hoa(S)
    X_sao = X - X.mean(axis=0)
    Y, theta = kq_ica["Y_sao"], kq_ica["theta"]

    axs[0].scatter(Z[:, 0], Z[:, 1], **kw)
    axs[0].set_title("(a) Nguồn gốc: hình vuông")
    axs[0].set_xlabel("$s_1$"); axs[0].set_ylabel("$s_2$")

    axs[1].scatter(X_sao[:, 0], X_sao[:, 1], **kw)
    axs[1].set_title("(b) Trộn 2 micro: hình bình hành")
    axs[1].set_xlabel("$x_1^*$"); axs[1].set_ylabel("$x_2^*$")

    axs[2].scatter(Y[:, 0], Y[:, 1], **kw)
    axs[2].axhline(0, color=CAM, lw=1.2, ls="--", alpha=0.8)
    axs[2].axvline(0, color=CAM, lw=1.2, ls="--", alpha=0.8)
    V = ma_tran_quay(theta)
    for k in range(2):
        axs[2].annotate("", xy=1.9 * V[k], xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=XANH, lw=2.0, mutation_scale=13))
    axs[2].set_title("(c) Làm trắng (Bước 1–3): vuông nhưng nghiêng")
    axs[2].set_xlabel("$y_1^*$"); axs[2].set_ylabel("$y_2^*$")

    axs[3].scatter(dg_ica["S_khop"][:, 0], dg_ica["S_khop"][:, 1], **kw)
    axs[3].set_title(f"(d) ICA (xoay θ* = {theta:.3f} rad): thẳng lại")
    axs[3].set_xlabel(r"$\hat{s}_1$"); axs[3].set_ylabel(r"$\hat{s}_2$")

    for ax in axs:
        ax.set_aspect("equal", adjustable="datalim")

    chu_thich = [
        Line2D([], [], color=CAM, ls="--", lw=1.4, label="trục tọa độ sau làm trắng (chưa khớp cạnh hình vuông)"),
        Line2D([], [], color=XANH, lw=2.0, label="hướng cạnh hình vuông mà ICA tìm ra để xoay thẳng"),
    ]
    fig.legend(handles=chu_thich, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(duong_dan)
    plt.close(fig)


def ve_hinh_3_ham_tuong_phan(kq_ica, duong_dan):
    """Hình 3: Hàm tương phản độ nhọn K(theta) trên [0, 2pi] với 4 cực đại cách nhau pi/2."""
    Y = kq_ica["Y_sao"]
    thetas = np.linspace(0.0, 2 * np.pi, 721)
    K = ham_tuong_phan(Y, thetas)
    cuc_dai = kq_ica["theta"] + np.arange(4) * np.pi / 2
    K_dinh = ham_tuong_phan(Y, cuc_dai)

    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(thetas, K, color=XANH, lw=2.0, label=r"$K(\theta) = |\kappa_1(\theta)| + |\kappa_2(\theta)|$")
    ax.scatter(cuc_dai, K_dinh, s=50, color=CAM, zorder=3, edgecolor="white", linewidth=1.5,
               label="4 cực đại tương đương (cách nhau π/2)")
    for th, k in zip(cuc_dai, K_dinh):
        ax.annotate(f"θ = {th:.3f}", (th, k), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9.5, fontweight="bold", color=CHU)

    ax.set_ylim(1.2, K.max() * 1.22)
    ax.set_xticks(np.arange(0, 2 * np.pi + 0.01, np.pi / 2), ["0", "π/2", "π", "3π/2", "2π"])
    ax.set_xlabel("Góc xoay θ (rad)")
    ax.set_ylabel("Hàm tương phản K(θ)")
    ax.set_title("Tìm góc xoay tối ưu bằng cực đại hóa độ nhọn K(θ)  (Hình 9.13 trong sách)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(duong_dan)
    plt.close(fig)


def ve_hinh_4_tap_rut_gon(kq, theta_ref, duong_dan):
    """Hình 4: Tập dữ liệu rút gọn — chỉ dùng N điểm ngẫu nhiên để học ma trận tách trộn W."""
    N = kq["N"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    ax1.plot(N, kq["theta_tb"], "-o", ms=5, color=XANH, label="θ* trung bình (30 lần chọn ngẫu nhiên)")
    ax1.axhline(theta_ref, color=CHU, ls="--", lw=1.2, label=f"θ* khi dùng đủ 6000 điểm = {theta_ref:.3f}")
    ax1.axvline(40, color=XAM, ls=":", lw=1.2)
    ax1.set_ylim(0.32, 0.54)
    ax1.text(44, 0.515, "N = 40 (gợi ý sách)", fontsize=9, color=CHU_PHU)
    ax1.set_xscale("log")
    ax1.set_xlabel("Số điểm dữ liệu ngẫu nhiên N")
    ax1.set_ylabel("Góc quay tối ưu θ* (rad)")
    ax1.set_title("(a) Góc quay θ* ổn định khi N đủ lớn (Hình 9.15)")
    ax1.legend(loc="lower right")

    ax2.plot(N, kq["rho_ica"], "-o", ms=5, color=XANH, label="ICA")
    ax2.axvline(40, color=XAM, ls=":", lw=1.2)
    ax2.set_xscale("log")
    ax2.set_ylim(0.92, 1.01)
    ax2.set_xlabel("Số điểm dữ liệu ngẫu nhiên N")
    ax2.set_ylabel("Độ giống dạng sóng |ρ| trên toàn bộ tín hiệu")
    ax2.set_title("(b) Độ chính xác tách nguồn khi học W từ N điểm")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(duong_dan)
    plt.close(fig)


# ============================================================================
# 5. CHƯƠNG TRÌNH CHÍNH
# ============================================================================
def main():
    thu_muc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ket_qua_ica")
    os.makedirs(thu_muc, exist_ok=True)
    rng = np.random.default_rng(SEED)
    thiet_lap_kieu_ve()
    np.set_printoptions(precision=4, suppress=True)

    dong = []
    def ghi(s=""):
        print(s)
        dong.append(s)

    # 1. Tạo dữ liệu và chạy ICA
    t, S = tao_nguon(N_MAU)
    X = tron_tin_hieu(S)
    ica = chay_ica(X)
    dg_ica = danh_gia_rho(S, ica["S"])

    ghi("=" * 68)
    ghi(" KẾT QUẢ MÔ PHỎNG ICA HAI MICRO — Mục 9.3 (Holmes)")
    ghi("=" * 68)
    ghi(f"Nguồn: s1 = sin(pi t), s2 = sin(1.7 pi t - 5), t ∈ [0, 10], n = {N_MAU}")
    ghi(f"Tương quan mẫu giữa hai nguồn: rho(s1, s2) = {np.corrcoef(S.T)[0, 1]:+.4f}")
    ghi("Mô hình trộn: M1 = 2 S1 + S2,  M2 = 3 S1 - 2 S2")
    ghi()
    ghi("--- Các thông số chính của ICA ---")
    ghi(f"Giá trị riêng hiệp phương sai: D = diag({ica['d'][0]:.4f}, {ica['d'][1]:.4f})")
    ghi(f"Góc quay tối ưu: theta* = {ica['theta']:.4f} rad")
    ghi(f"4 cực đại của K(theta) trên [0, 2pi): {np.round(ica['theta'] + np.arange(4) * np.pi / 2, 3)}")
    ghi(f"Ma trận tách trộn W =\n{ica['W']}")
    ghi(f"Kiểm tra tích W A (gần đường chéo => đã tách được nguồn) =\n{ica['W'] @ A_TRON}")
    ghi()
    ghi("--- Độ chính xác tách nguồn của ICA (|rho|) ---")
    ghi(f"{'|rho| S1':>12}{'|rho| S2':>12}{'Trung bình':>14}")
    ghi(f"{dg_ica['rho'][0]:>12.4f}{dg_ica['rho'][1]:>12.4f}{dg_ica['rho_tb']:>14.4f}")
    ghi()

    # Vẽ 3 hình cốt lõi
    ve_hinh_1_tin_hieu(t, S, X, dg_ica, ica["theta"],
                       os.path.join(thu_muc, "01_tin_hieu_goc_hon_hop_tach.png"))
    ve_hinh_2_hinh_hoc(S, X, ica, dg_ica,
                       os.path.join(thu_muc, "02_hinh_hoc_ICA.png"))
    ve_hinh_3_ham_tuong_phan(ica,
                             os.path.join(thu_muc, "03_ham_tuong_phan_K_theta.png"))

    # 2. Tập dữ liệu rút gọn (Hình 9.15)
    kq_N = thu_nghiem_so_mau(S, X, ica["theta"], rng)
    ve_hinh_4_tap_rut_gon(kq_N, ica["theta"],
                          os.path.join(thu_muc, "04_tap_du_lieu_rut_gon.png"))
    ghi("--- Tập dữ liệu rút gọn: học W từ N điểm ngẫu nhiên (trung bình 30 lần) ---")
    ghi(f"{'N':>8}{'theta* TB':>14}{'|rho| ICA':>14}")
    for N, th, ri in zip(kq_N["N"], kq_N["theta_tb"], kq_N["rho_ica"]):
        ghi(f"{N:>8}{th:>14.4f}{ri:>14.4f}")

    with open(os.path.join(thu_muc, "ket_qua_danh_gia.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(dong) + "\n")
    print(f"\nĐã lưu 4 hình PNG và ket_qua_danh_gia.txt vào: {thu_muc}")


if __name__ == "__main__":
    main()
