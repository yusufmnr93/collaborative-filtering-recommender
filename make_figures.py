import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Carlito", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 300})
R = json.load(open("results/results.json"))
C = {"Acak": "#BDBDBD", "Popularitas": "#7A7A7A", "User-based CF": "#C8741F", "Item-based CF": "#1F5F99",
     "SVD (matrix factorization)": "#4E9A6B", "Oracle (probabilitas sebenarnya)": "#222222"}
SHORT = {"Acak": "Acak", "Popularitas": "Popularitas", "User-based CF": "User-CF", "Item-based CF": "Item-CF",
         "SVD (matrix factorization)": "SVD", "Oracle (probabilitas sebenarnya)": "Oracle"}

# ---- Gambar 1: alur
fig, ax = plt.subplots(figsize=(3.4, 3.7)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 11)
steps = [("Bangkitkan data simulasi", "100 pelanggan × 60 produk, 1.000 transaksi"),
         ("Bentuk matriks pelanggan–produk", "nilai log(1 + jumlah pembelian)"),
         ("Pisahkan menurut waktu", "763 baris latih (Jan–Sep), 237 baris uji (Okt–Des)"),
         ("Hitung skor dan peringkat produk baru", "Popularitas, User-CF, Item-CF, SVD"),
         ("Ukur kualitas daftar rekomendasi", "Precision, Recall, HitRate, NDCG @K")]
h, gap, y = 1.7, 0.55, 10.7
for i, (t, s) in enumerate(steps):
    ax.add_patch(FancyBboxPatch((0.3, y - h), 9.4, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc="#EEF3F8", ec="#9DB3C8", lw=0.8))
    ax.text(5, y - 0.62, t, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#222")
    ax.text(5, y - 1.2, s, ha="center", va="center", fontsize=7.4, color="#444")
    if i < len(steps) - 1: ax.annotate("", xy=(5, y - h - gap + 0.08), xytext=(5, y - h - 0.05), arrowprops=dict(arrowstyle="-|>", color="#6B7F94", lw=0.9))
    y -= h + gap
fig.savefig("figures/gambar1_alur.png", bbox_inches="tight", pad_inches=0.05); plt.close()

# ---- Gambar 2: deskripsi data
d = pd.read_csv("data/dataset_transaksi_pelanggan.csv", parse_dates=["transaction_date"])
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2), gridspec_kw={"width_ratios": [1.5, 1]})
m = d.groupby(d.transaction_date.dt.month).size()
cols = ["#8FB0CF" if k < 10 else "#1F5F99" for k in m.index]
axs[0].bar(m.index, m.values, color=cols, width=0.75); axs[0].set_xticks([1, 4, 7, 10, 12]); axs[0].set_xticklabels(["Jan", "Apr", "Jul", "Okt", "Des"])
axs[0].set_ylabel("Transaksi per bulan"); axs[0].set_ylim(0, 110); axs[0].text(11, 100, "uji", ha="center", fontsize=7.5, color="#1F5F99")
n = d.groupby("customer_id").size(); axs[1].hist(n, bins=range(4, 30, 2), color="#8FB0CF", ec="white")
axs[1].set_xlabel("Transaksi per pelanggan"); axs[1].set_ylabel("Pelanggan")
fig.tight_layout(w_pad=1.2); fig.savefig("figures/gambar2_data.png", bbox_inches="tight", pad_inches=0.05); plt.close()

# ---- Gambar 3: NDCG@10 dengan CI (data utama) + HitRate
ms = ["Acak", "Popularitas", "User-based CF", "Item-based CF", "SVD (matrix factorization)", "Oracle (probabilitas sebenarnya)"]
fig, ax = plt.subplots(figsize=(3.5, 2.35))
for i, mm in enumerate(ms):
    v = R["metrics"][mm]["NDCG@10"]; lo, hi = R["ci"][mm]["NDCG@10"]
    ax.bar(i, v, color=C[mm], width=0.68); ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color="#222", capsize=2.5, lw=0.9)
    ax.text(i, hi + 0.008, f"{v:.3f}".replace(".", ","), ha="center", fontsize=7.4)
ax.set_xticks(range(len(ms))); ax.set_xticklabels([SHORT[m] for m in ms], fontsize=7.8); ax.set_ylabel("NDCG@10"); ax.set_ylim(0, 0.38)
fig.tight_layout(); fig.savefig("figures/gambar3_ndcg.png", bbox_inches="tight", pad_inches=0.05); plt.close()

# ---- Gambar 4: ketahanan 30 dataset (boxplot NDCG@10)
rob = R["robust"]; ms2 = ["Popularitas", "User-based CF", "Item-based CF", "SVD (matrix factorization)", "Oracle (probabilitas sebenarnya)"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
data = [[r[m][0] for r in rob] for m in ms2]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="#111", lw=1.2), flierprops=dict(marker="o", ms=2.5, mfc="#888", mec="none"))
for p, m in zip(bp["boxes"], ms2): p.set_facecolor(C[m]); p.set_alpha(0.85); p.set_edgecolor("#333")
ax.axhline(np.mean([r["Acak"][0] for r in rob]), color="#999", ls=":", lw=1); ax.text(5.45, 0.112, "acak", fontsize=7, color="#777", ha="right")
ax.set_xticks(range(1, 6)); ax.set_xticklabels([SHORT[m] for m in ms2], fontsize=7.8); ax.set_ylabel("NDCG@10 (30 dataset)")
fig.tight_layout(); fig.savefig("figures/gambar4_ketahanan.png", bbox_inches="tight", pad_inches=0.05); plt.close()

# ---- Gambar 5: kepadatan data
dn = R["density"]; xs = [1000, 2000, 4000]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for m, ls in (("Popularitas", "-"), ("User-based CF", "-"), ("Item-based CF", "-"), ("Oracle (probabilitas sebenarnya)", "--")):
    y = [dn[str(x)]["mean"][m] for x in xs]; ax.plot(xs, y, ls, marker="o", ms=3.8, color=C[m], lw=1.6, label=SHORT[m])
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["1.000", "2.000", "4.000"]); ax.minorticks_off()
ax.set_xlabel("Jumlah transaksi dalam dataset"); ax.set_ylabel("NDCG@10 (rata-rata 20 dataset)"); ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2)
ax.set_ylim(0.15, 0.45); fig.tight_layout(); fig.savefig("figures/gambar5_kepadatan.png", bbox_inches="tight", pad_inches=0.05); plt.close()
print("ok")
