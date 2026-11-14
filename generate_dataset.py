"""Pembangkit dataset simulasi transaksi retail untuk sistem rekomendasi produk.

Skenario: toko retail/minimarket dengan 100 pelanggan, 60 produk (6 kategori),
1.000 baris transaksi selama Januari-Desember 2025.
Satu baris = satu pembelian satu produk oleh satu pelanggan pada satu tanggal.
"""
import numpy as np, pandas as pd, sys

N_CUST, N_PROD, N_TRX, N_SEG = 100, 60, 1000, 5
MIN_TRX = 4

CATEGORIES = {
 "Makanan Pokok": [("Beras 5 kg",70000),("Minyak Goreng 2 L",38000),("Gula Pasir 1 kg",17000),("Tepung Terigu 1 kg",13000),
                   ("Mi Instan (5 pcs)",16000),("Telur Ayam 1 kg",30000),("Kecap Manis 600 ml",22000),("Garam Dapur 500 g",6000),
                   ("Santan Instan 200 ml",9000),("Bumbu Racik",5000)],
 "Minuman": [("Air Mineral 600 ml (6 pcs)",20000),("Teh Celup (25 pcs)",8000),("Kopi Sachet (10 pcs)",14000),("Susu UHT 1 L",19000),
             ("Sirup 500 ml",18000),("Minuman Isotonik",8000),("Teh Botol (6 pcs)",24000),("Susu Kental Manis",12000),
             ("Jus Kemasan 1 L",17000),("Minuman Energi",7000)],
 "Camilan": [("Keripik Kentang",11000),("Biskuit Cokelat",9000),("Wafer",7000),("Kacang Kulit",12000),
             ("Cokelat Batang",15000),("Permen (bungkus)",6000),("Kerupuk Udang",10000),("Roti Tawar",16000),
             ("Popcorn Siap Saji",8000),("Agar-agar Siap Makan",5000)],
 "Rumah Tangga": [("Deterjen Bubuk 800 g",24000),("Pewangi Pakaian",15000),("Sabun Cuci Piring 800 ml",14000),("Pembersih Lantai 800 ml",16000),
                  ("Tisu Gulung (4 pcs)",18000),("Kantong Sampah",9000),("Pengharum Ruangan",21000),("Spons Cuci Piring",6000),
                  ("Obat Nyamuk Bakar",7000),("Cairan Pemutih",11000)],
 "Perawatan Diri": [("Sampo 170 ml",19000),("Sabun Mandi Cair 450 ml",26000),("Pasta Gigi 120 g",12000),("Sikat Gigi",9000),
                    ("Deodoran",18000),("Sabun Wajah",23000),("Pelembap Tubuh",28000),("Pembalut Wanita",14000),
                    ("Tabir Surya",35000),("Pencukur Kumis",12000)],
 "Bayi & Anak": [("Popok Bayi (isi 30)",65000),("Susu Formula 400 g",95000),("Bubur Bayi",15000),("Tisu Basah Bayi",14000),
                 ("Sabun Bayi",17000),("Minyak Telon",16000),("Botol Susu",35000),("Biskuit Bayi",13000),
                 ("Bedak Bayi",15000),("Susu Anak 1+ 800 g",110000)],
}
SEG_NAMES = ["Keluarga muda","Mahasiswa/anak kos","Pekerja kantoran","Pencinta masak","Rumah tangga hemat"]
CAT_NAMES = list(CATEGORIES)
# afinitas dasar kategori x segmen (asumsi skenario)
CAT_SEG = np.array([
 #  Kel  Mhs  Kerja Masak Hemat
 [1.0, 1.0, 0.7, 1.8, 1.4],   # Makanan Pokok
 [1.0, 1.5, 1.6, 0.8, 0.7],   # Minuman
 [0.9, 1.8, 1.4, 0.4, 0.5],   # Camilan
 [1.4, 0.5, 0.7, 1.3, 1.6],   # Rumah Tangga
 [0.8, 1.3, 1.7, 0.7, 0.9],   # Perawatan Diri
 [2.2, 0.1, 0.4, 0.5, 0.6],   # Bayi & Anak
])

def build(seed=42, drift=True, pop_exp=0.6, n_trx=N_TRX):
    rng = np.random.default_rng(seed)
    # --- katalog produk
    prods = []
    for ci,(c,items) in enumerate(CATEGORIES.items()):
        for j,(n,p) in enumerate(items):
            prods.append(dict(product_id=f"P{len(prods)+1:03d}", product_name=n, category=c, cat_idx=ci, base_price=p))
    prods = pd.DataFrame(prods)
    # afinitas produk-segmen: dasar kategori x variasi lognormal tingkat produk (struktur di luar kategori)
    A = CAT_SEG[prods.cat_idx.values] * rng.lognormal(0, 0.55, size=(N_PROD, N_SEG))
    pop = rng.pareto(3.0, N_PROD) + 1.0            # daya tarik umum (long tail)
    pop = pop / pop.mean()
    # --- pelanggan: campuran segmen (satu dominan)
    dom = rng.integers(0, N_SEG, N_CUST)
    alpha = np.full((N_CUST, N_SEG), 0.35); alpha[np.arange(N_CUST), dom] = 3.0
    theta = np.vstack([rng.dirichlet(a) for a in alpha])
    # sebagian pelanggan bergeser ke segmen lain setelah Juli (pergeseran preferensi)
    theta2 = theta.copy()
    shifters = rng.random(N_CUST) < 0.25
    for u in np.where(shifters)[0]:
        new = rng.integers(0, N_SEG); mix = np.full(N_SEG, 0.0); mix[new] = 1
        theta2[u] = 0.5*theta[u] + 0.5*mix
    # --- jumlah transaksi per pelanggan (heterogen)
    w = rng.gamma(2.0, 1.0, N_CUST); w /= w.sum()
    n_u = MIN_TRX + rng.multinomial(n_trx - MIN_TRX*N_CUST, w)
    # --- tanggal & produk
    start = pd.Timestamp("2025-01-01"); ndays = 365
    rows = []
    def probs(u, month):
        th = theta2[u] if (drift and shifters[u] and month >= 7) else theta[u]
        s = (A @ th) * (pop ** pop_exp)
        s = s ** 1.5                                  # mempertajam preferensi
        p = s / s.sum()
        return 0.88*p + 0.12*np.ones(N_PROD)/N_PROD   # 12% pembelian acak (derau)
    P_true = np.vstack([probs(u, 1) for u in range(N_CUST)])
    P_late = np.vstack([probs(u, 12) for u in range(N_CUST)])
    for u in range(N_CUST):
        days = np.sort(rng.integers(0, ndays, n_u[u]))
        for d in days:
            dt = start + pd.Timedelta(days=int(d))
            p = probs(u, dt.month)
            i = rng.choice(N_PROD, p=p)
            qty = int(min(1 + rng.geometric(0.55) - 1, 6))
            price = int(round(prods.base_price[i] * rng.uniform(0.95, 1.05) / 500) * 500)
            rows.append((u, i, dt, qty, price))
    df = pd.DataFrame(rows, columns=["u","i","transaction_date","quantity","unit_price"]).sort_values(["transaction_date","u"]).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{k+1:04d}" for k in range(len(df))])
    df["customer_id"] = [f"C{u+1:03d}" for u in df.u]
    df["product_id"] = prods.product_id.values[df.i]
    df["product_name"] = prods.product_name.values[df.i]
    df["category"] = prods.category.values[df.i]
    df["total_amount"] = df.quantity * df.unit_price
    df["transaction_date"] = df.transaction_date.dt.strftime("%Y-%m-%d")
    out = df[["transaction_id","customer_id","product_id","product_name","category","transaction_date","quantity","unit_price","total_amount"]]
    truth = dict(P_true=P_true, P_late=P_late, theta=theta, dom=dom, A=A, pop=pop, shifters=shifters)
    return out, prods, truth

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    out, prods, truth = build(seed)
    out.to_csv("data/dataset_transaksi_pelanggan.csv", index=False)
    prods.drop(columns="cat_idx").to_csv("data/katalog_produk.csv", index=False)
    pd.DataFrame({"customer_id":[f"C{u+1:03d}" for u in range(N_CUST)],
                  "segmen_dominan_laten":[SEG_NAMES[k] for k in truth["dom"]]}).to_csv("data/kunci_segmen_laten.csv", index=False)
    print(out.shape, out.customer_id.nunique(), out.product_id.nunique())
    print(out.head())
