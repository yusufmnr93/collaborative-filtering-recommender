import json, re
gen = open("generate_dataset.py").read().split('if __name__ == "__main__":')[0]
exp = open("run_experiment.py").read().split('if __name__ == "__main__":')[0]
exp = exp.replace("from generate_dataset import build, N_CUST, N_PROD\n", "").replace("import json, numpy as np, pandas as pd, itertools\nfrom scipy.stats import wilcoxon\n", "from scipy.stats import wilcoxon\n")
gen = gen.replace('"""Pembangkit dataset simulasi transaksi retail untuk sistem rekomendasi produk.', '"""Pembangkit dataset simulasi transaksi retail untuk sistem rekomendasi produk.')

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

cells = [
md("""# Pengembangan Sistem Rekomendasi Produk Berdasarkan Riwayat Transaksi Pelanggan Menggunakan Collaborative Filtering

Notebook ini mereproduksi seluruh eksperimen pada laporan: pembangkitan dataset simulasi (100 pelanggan, 60 produk, 1.000 transaksi),
pemisahan data kronologis, pemilihan hiperparameter pada jendela validasi, evaluasi Popularitas / User-CF / Item-CF / SVD / Acak / Oracle,
serta uji ketahanan. Jalankan sel dari atas ke bawah (*Runtime → Run all*). Semua pustaka sudah tersedia di Google Colab.

**Catatan:** data bersifat sintetis. Pola pelanggan serupa ditanamkan oleh pembangkit data, sehingga hasil tidak membuktikan kinerja pada data nyata."""),
code("""import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
np.set_printoptions(suppress=True)"""),
md("## 1. Pembangkitan dataset simulasi\nAsumsi, distribusi, dan aturan pembangkitan dijelaskan pada Tabel 2 laporan dan pada komentar kode di bawah."),
code(gen.replace("import numpy as np, pandas as pd, sys\n", "")),
code("""df, prods, truth = build(seed=42)
df.to_csv("dataset_transaksi_pelanggan.csv", index=False)       # dataset utama (1.000 baris)
prods.drop(columns="cat_idx").to_csv("katalog_produk.csv", index=False)
print(df.shape)
df.head()"""),
md("## 2. Pemeriksaan kualitas data"),
code("""d = df.copy(); d["transaction_date"] = pd.to_datetime(d["transaction_date"])
print("ID ganda        :", d.transaction_id.duplicated().sum())
print("Nilai kosong    :", int(d.isna().sum().sum()))
print("Rentang tanggal :", d.transaction_date.min().date(), "s.d.", d.transaction_date.max().date())
print("total_amount = quantity x unit_price :", bool((d.quantity * d.unit_price == d.total_amount).all()))
print("Transaksi/pelanggan:", d.groupby("customer_id").size().agg(["min","median","mean","max"]).round(2).to_dict())
print("Pembelian/produk   :", d.groupby("product_id").size().agg(["min","median","mean","max"]).round(2).to_dict())
pairs = d.drop_duplicates(["customer_id","product_id"])
print("Kepadatan matriks  :", round(len(pairs)/(N_CUST*N_PROD), 4), "| pembelian ulang:", round(1-len(pairs)/len(d), 3))

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
d.groupby(d.transaction_date.dt.month).size().plot.bar(ax=ax[0], color="#8FB0CF"); ax[0].set_title("Transaksi per bulan")
d.groupby("customer_id").size().plot.hist(bins=range(4, 30, 2), ax=ax[1], color="#8FB0CF"); ax[1].set_title("Transaksi per pelanggan")
plt.tight_layout(); plt.show()"""),
md("## 3. Model, metrik, dan pemilihan hiperparameter\nPembagian: latih awal Jan–Jun, validasi Jul–Sep (memilih hiperparameter), latih akhir Jan–Sep, uji Okt–Des.\nKandidat = produk yang belum pernah dibeli pelanggan pada data latih; relevan = produk baru yang dibeli pada periode uji."),
code(exp),
md("## 4. Eksperimen utama (dataset seed 42)"),
code("""rng = np.random.default_rng(2025)
cust = [f"C{i+1:03d}" for i in range(N_CUST)]; prod = list(prods.product_id)
best, tlog = tune(df, cust, prod)
print("Hiperparameter terpilih:", {k: list(map(int, v)) for k, v in best.items()})

out, recs, (tr, te, Rtr, Rte, scores) = run_all(df, truth, cust, prod, best, rng)
print("Latih:", len(tr), "baris | Uji:", len(te), "baris | pelanggan terevaluasi:", len(out["Popularitas"]))

rows = {}
for m, e in out.items():
    items = set(); [items.update(v[:10]) for v in recs.get(m, {}).values()]
    rows[m] = {"P@5": e["P@5"].mean(), "R@10": e["R@10"].mean(), "HR@10": e["HR@10"].mean(), "NDCG@10": e["NDCG@10"].mean(),
               "Cov@10": len(items)/N_PROD if m in recs else np.nan}
hasil = pd.DataFrame(rows).T.round(4); hasil"""),
code("""# Selang kepercayaan 95% (bootstrap pelanggan, 2.000 resampel) dan selisih berpasangan terhadap Popularitas
ci = {m: {c: boot(e[c].values, rng=rng) for c in ("NDCG@10", "HR@10", "P@5", "R@10")} for m, e in out.items()}
for m in ["Acak", "Popularitas", "User-based CF", "Item-based CF", "SVD (matrix factorization)", "Oracle (probabilitas sebenarnya)"]:
    lo, hi = ci[m]["NDCG@10"]; print(f"{m:34s} NDCG@10 = {out[m]['NDCG@10'].mean():.4f}  [{lo:.3f}, {hi:.3f}]")
print()
for m in ["Item-based CF", "User-based CF", "SVD (matrix factorization)"]:
    for c in ("NDCG@10", "HR@10"):
        d_ = out[m][c].values - out["Popularitas"][c].values; lo, hi = boot(d_, rng=rng)
        print(f"{m:30s} {c:8s} selisih vs Popularitas = {d_.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")"""),
md("""## 5. Ketahanan: 30 dataset hasil pembangkitan ulang
Seluruh langkah (termasuk pemilihan hiperparameter) diulang pada tiap dataset. Sel ini memakan waktu sekitar 1 menit."""),
code("""N_SEEDS = 30
rob = []
for sd in range(1, N_SEEDS + 1):
    d2, p2, t2 = build(1000 + sd); b2, _ = tune(d2, cust, prod)
    o2, _, _ = run_all(d2, t2, cust, prod, b2, np.random.default_rng(sd))
    rob.append({m: o2[m]["NDCG@10"].mean() for m in o2})
rob = pd.DataFrame(rob)
print(pd.DataFrame({"rata-rata": rob.mean(), "simpangan baku": rob.std(ddof=1)}).round(3))
for m in ["User-based CF", "Item-based CF", "SVD (matrix factorization)"]:
    dd = rob[m] - rob["Popularitas"]
    print(f"{m:30s} selisih rata-rata {dd.mean():+.4f} | unggul {int((dd>0).sum())}/{N_SEEDS} | Wilcoxon p = {wilcoxon(dd).pvalue:.3f}")
rob.boxplot(column=["Popularitas","User-based CF","Item-based CF","SVD (matrix factorization)","Oracle (probabilitas sebenarnya)"], rot=15)
plt.ylabel("NDCG@10"); plt.show()"""),
md("""## 6. (Opsional) Pengaruh kepadatan data
Mengubah `n_trx` pada `build()` memperbesar jumlah transaksi dengan 100 pelanggan dan 60 produk yang sama. Pada laporan dipakai 20 dataset per kondisi
(sekitar 5 menit untuk 4.000 transaksi); di sini default-nya 5 dataset agar cepat. Ubah `RUN_DENSITY = True` untuk menjalankan."""),
code("""RUN_DENSITY, N_DS = False, 5
if RUN_DENSITY:
    for n in (1000, 2000, 4000):
        r_ = []
        for sd in range(1, N_DS + 1):
            d3, p3, t3 = build(7000 + sd, n_trx=n); b3, _ = tune(d3, cust, prod)
            o3, _, _ = run_all(d3, t3, cust, prod, b3, np.random.default_rng(sd))
            r_.append({m: o3[m]["NDCG@10"].mean() for m in ("Acak","Popularitas","User-based CF","Item-based CF")})
        print(n, pd.DataFrame(r_).mean().round(3).to_dict())"""),
md("""## 7. Interpretasi singkat
* Semua model jauh di atas urutan acak, tetapi pada 1.000 transaksi selisihnya terhadap **popularitas** kecil dan tidak bermakna (selang kepercayaan mencakup nol).
* CF menghasilkan daftar yang jauh lebih **beragam** (cakupan katalog 62–77% vs 32%).
* Keunggulan akurasi CF baru konsisten ketika data lebih padat (≈4.000 transaksi).
* Nilai Oracle (batas atas) hanya sekitar 0,29: tugas ini berderau sejak awal (12% pembelian acak).
* Data sintetis: hasil tidak boleh diklaim terbukti pada kondisi nyata."""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("Eksperimen_Rekomendasi_CF.ipynb", "w"), ensure_ascii=False, indent=1)
# uji: jalankan semua sel kode sebagai satu skrip
src = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
open("/tmp/nb_test.py", "w").write("import matplotlib\nmatplotlib.use('Agg')\n" + src.replace("plt.show()", "plt.close('all')"))
print("notebook ok,", len(cells), "sel")
