#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
REPRODUKSI SISTEM REKOMENDASI FILM: HYBRID USER-BASED DAN ITEM-BASED CF

Paper yang direproduksi:
  Fitriyeh, F., Haqqi, N., Choiriyah, L. M., Ifada, N. (2024).
  "Dampak pembobotan pada metode hybrid user-based dan item-based untuk
  sistem rekomendasi film". CoSciTech Vol. 5 No. 3, hal. 516-525.
  DOI: 10.37859/coscitech.v5i3.7637

Alur (sesuai paper):
  1. Bentuk 4 matriks: user-rating, item-rating, user-genre, item-genre
  2. Hitung similarity Cosine dan Pearson untuk tiap matriks  -> 8 komponen
       URC, URP, IRC, IRP, UGC, UGP, IGC, IGP
  3. Prediksi rating dengan Weighted Sum of Deviations (K tetangga terdekat)
  4. Gabung 8 prediksi dengan kombinasi linear berbobot (5 skema bobot)
  5. Ambil Top-N film yang BELUM dirating user, hitung NDCG@N
  6. Rata-rata dari 5-fold cross validation

ASUMSI (paper tidak menjelaskan detailnya, jadi ini pilihan saya):
  A1. Fold dibuat acak pada seluruh 100.000 rating (seed tetap), 80% latih / 20% uji.
  A2. Film dianggap relevan jika ada di data uji user tersebut (rating berapa pun).
  A3. Matriks genre dipakai untuk mencari tetangga (similarity); rating yang
      diprediksi tetap dihitung dari deviasi rating tetangga (Weighted Sum of Deviations).
  A4. Tetangga = K user/film paling mirip (selain dirinya sendiri) dari seluruh
      kandidat; hanya tetangga yang sudah merating target yang ikut menghitung.
  A5. Jika tidak ada tetangga yang bisa dipakai, prediksi = rata-rata user/film itu.
  A6. NDCG sesuai Persamaan (9)-(11) paper: IDCG(N) = sum_{n=1..N} 1/log2(1+n),
      dirata-rata atas user yang punya data uji.
  A7. Persamaan (7) paper menulis suku ke-7 sebagai IRC; di sini dipakai IGC
      (sesuai penjelasan paper).

Cara pakai:
  python reproduksi_hybrid_cf.py --selftest         # cek rumus vs hitungan manual
  python reproduksi_hybrid_cf.py --max-folds 1 --ks 5   # uji cepat
  python reproduksi_hybrid_cf.py                    # penuh: 5 fold, K = 5..60

Dataset: MovieLens 100K (GroupLens). Jika folder ml-100k belum ada, skrip
mengunduhnya otomatis dari https://files.grouplens.org/datasets/movielens/ml-100k.zip
"""
import argparse
import io
import os
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# Urutan komponen = urutan bobot omega_1..omega_8 di Tabel 1 paper
COMPONENTS = ["URC", "URP", "IRC", "IRP", "UGC", "UGP", "IGC", "IGP"]
SCHEMES = {
    "Setara": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
    "LDUB":   [0.15, 0.15, 0.10, 0.10, 0.15, 0.15, 0.10, 0.10],
    "SDUB":   [0.20, 0.20, 0.05, 0.05, 0.20, 0.20, 0.05, 0.05],
    "LDIB":   [0.10, 0.10, 0.15, 0.15, 0.10, 0.10, 0.15, 0.15],
    "SDIB":   [0.05, 0.05, 0.20, 0.20, 0.05, 0.05, 0.20, 0.20],
}
EPS = 1e-12


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def ensure_data(path):
    """Pastikan folder ml-100k ada; kalau belum, unduh dari GroupLens."""
    if os.path.exists(os.path.join(path, "u.data")):
        return path
    print(f"Folder '{path}' tidak ditemukan, mengunduh dari GroupLens ...")
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with urllib.request.urlopen(URL, timeout=120) as resp:
        buf = resp.read()
    zipfile.ZipFile(io.BytesIO(buf)).extractall(parent)
    return os.path.join(parent, "ml-100k")


def load_data(path):
    """Kembalikan array rating [user, item, rating] (0-based) dan matriks genre item-genre."""
    d = pd.read_csv(os.path.join(path, "u.data"), sep="\t", names=["u", "i", "r", "t"])
    ratings = d[["u", "i", "r"]].to_numpy().astype(np.int64)
    ratings[:, :2] -= 1
    item = pd.read_csv(os.path.join(path, "u.item"), sep="|", header=None, encoding="latin-1")
    genre = item.iloc[:, 5:24].to_numpy(dtype=float)  # 19 kolom genre (0/1)
    return ratings, genre


def to_matrix(ratings, n_users, n_items):
    """Matriks rating R (0 = belum dirating) dan mask M (1 = sudah dirating)."""
    R = np.zeros((n_users, n_items))
    R[ratings[:, 0], ratings[:, 1]] = ratings[:, 2]
    return R, (R > 0).astype(float)


# ----------------------------------------------------------------------------
# Similarity (Persamaan 1-4)
# ----------------------------------------------------------------------------
def sim_rating(R, M, pearson):
    """
    Similarity antar BARIS R pada item yang sama-sama dirating (co-rated).
    Cosine : sum r_uk r_vk / (sqrt(sum r_uk^2) sqrt(sum r_vk^2))
    Pearson: sama, tapi r dikurangi rata-rata baris (rata-rata semua rating baris itu).
    Untuk similarity antar item, masukkan R.T dan M.T.
    """
    if pearson:
        mu = R.sum(1) / np.maximum(M.sum(1), 1)
        X = (R - mu[:, None]) * M
    else:
        X = R
    num = X @ X.T
    S2 = (X * X) @ M.T                  # S2[u,v] = sum over co-rated k of X_uk^2
    den = np.sqrt(S2 * S2.T)
    return np.divide(num, den, out=np.zeros_like(num), where=den > EPS)


def sim_genre(X, pearson):
    """Cosine / Pearson antar baris matriks genre (vektor padat)."""
    if pearson:
        X = X - X.mean(1, keepdims=True)
    nrm = np.linalg.norm(X, axis=1)
    den = np.outer(nrm, nrm)
    num = X @ X.T
    return np.divide(num, den, out=np.zeros_like(num), where=den > EPS)


def knn_weights(S, K):
    """Matriks sparse bobot: tiap baris berisi K tetangga dengan similarity tertinggi (tanpa diri sendiri)."""
    n = S.shape[0]
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, K - 1, axis=1)[:, :K]
    rows = np.repeat(np.arange(n), K)
    cols = idx.ravel()
    return sp.csr_matrix((S[rows, cols], (rows, cols)), shape=(n, n))


# ----------------------------------------------------------------------------
# Prediksi rating: Weighted Sum of Deviations (Persamaan 5-6)
# ----------------------------------------------------------------------------
def predict_user_based(W, D_user, M, mu_u):
    """P_ai = mu_a + sum_u sim(a,u)(r_ui - mu_u) / sum_u |sim(a,u)|, u = tetangga a yang merating i."""
    num = W @ D_user
    den = abs(W) @ M
    adj = np.divide(num, den, out=np.zeros_like(num), where=den > EPS)
    return mu_u[:, None] + adj


def predict_item_based(W, D_item, M, mu_i):
    """P_ia = mu_i + sum_j sim(i,j)(r_aj - mu_j) / sum_j |sim(i,j)|, j = tetangga i yang dirating a."""
    num = (W @ D_item.T).T
    den = (abs(W) @ M.T).T
    adj = np.divide(num, den, out=np.zeros_like(num), where=den > EPS)
    return mu_i[None, :] + adj


# ----------------------------------------------------------------------------
# Evaluasi NDCG (Persamaan 9-11)
# ----------------------------------------------------------------------------
def ndcg_curve(H, train_mask, test_mask, nmax=20):
    """Rata-rata NDCG@1..nmax atas user yang punya data uji. Film yang sudah dirating (latih) tidak direkomendasikan."""
    scores = np.where(train_mask, -np.inf, H)
    top = np.argpartition(-scores, nmax - 1, axis=1)[:, :nmax]
    ts = np.take_along_axis(scores, top, 1)
    top = np.take_along_axis(top, np.argsort(-ts, axis=1, kind="stable"), 1)
    hits = np.take_along_axis(test_mask, top, 1).astype(float)
    disc = 1.0 / np.log2(np.arange(2, nmax + 2))
    ndcg = np.cumsum(hits * disc, axis=1) / np.cumsum(disc)
    return ndcg[test_mask.any(1)].mean(0)


# ----------------------------------------------------------------------------
# Satu fold
# ----------------------------------------------------------------------------
def run_fold(train, test, genre, ks, n_users, n_items, nmax):
    R, M = to_matrix(train, n_users, n_items)
    test_mask = np.zeros((n_users, n_items), dtype=bool)
    test_mask[test[:, 0], test[:, 1]] = True
    train_mask = M > 0

    gm = R.sum() / M.sum()
    cnt_u, cnt_i = M.sum(1), M.sum(0)
    mu_u = np.where(cnt_u > 0, R.sum(1) / np.maximum(cnt_u, 1), gm)
    mu_i = np.where(cnt_i > 0, R.sum(0) / np.maximum(cnt_i, 1), gm)
    D_user = (R - mu_u[:, None]) * M
    D_item = (R - mu_i[None, :]) * M
    UG = M @ genre  # user-genre: jumlah film bergenre itu yang dirating user

    sims = {
        "URC": ("user", sim_rating(R, M, False)),
        "URP": ("user", sim_rating(R, M, True)),
        "IRC": ("item", sim_rating(R.T, M.T, False)),
        "IRP": ("item", sim_rating(R.T, M.T, True)),
        "UGC": ("user", sim_genre(UG, False)),
        "UGP": ("user", sim_genre(UG, True)),
        "IGC": ("item", sim_genre(genre, False)),
        "IGP": ("item", sim_genre(genre, True)),
    }
    out = {}
    for K in ks:
        preds = []
        for name in COMPONENTS:
            kind, S = sims[name]
            W = knn_weights(S, K)
            if kind == "user":
                preds.append(predict_user_based(W, D_user, M, mu_u))
            else:
                preds.append(predict_item_based(W, D_item, M, mu_i))
        P = np.stack(preds)  # 8 x users x items
        for sch, w in SCHEMES.items():
            H = np.tensordot(np.asarray(w), P, axes=1)
            out[(K, sch)] = ndcg_curve(H, train_mask, test_mask, nmax)
    return out


# ----------------------------------------------------------------------------
# Laporan
# ----------------------------------------------------------------------------
def report(df, outdir, ks, nmax):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(SCHEMES)
    print("\n=== 1. K terbaik per skema (diukur pada NDCG@%d) ===" % nmax)
    at_n = df[df.N == nmax].pivot(index="K", columns="skema", values="NDCG")[names]
    print(at_n.round(4).to_string())
    best_k = at_n.idxmax()
    print("K terbaik per skema:", dict(best_k))
    print("Paper: K = 5 terbaik untuk semua skema.")

    kref = 5 if 5 in ks else min(ks)
    sub = df[df.K == kref].pivot(index="N", columns="skema", values="NDCG")[names]
    show = [n for n in (1, 2, 3, 5, 10, 15, 16, 18, 19, 20) if n <= nmax]
    print("\n=== 2. NDCG@N untuk K = %d ===" % kref)
    print(sub.loc[show].round(4).to_string())

    print("\n=== 3. Skema pemenang untuk tiap N (K = %d) ===" % kref)
    win = sub.idxmax(axis=1)
    print(" ".join(f"N={n}:{win[n]}" for n in sub.index))
    print("Paper: SDUB unggul Top-2..15; LDUB unggul Top-16..18; Setara unggul N>18;")
    print("       LDIB dan SDIB kurang baik di semua N.")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in names:
        ax[0].plot(sub.index, sub[n], marker="o", ms=3, label=n)
    ax[0].set_title(f"NDCG@N tiap skema bobot (K = {kref})")
    ax[0].set_xlabel("N (panjang daftar rekomendasi)")
    ax[0].set_ylabel("NDCG")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    for n in names:
        ax[1].plot(at_n.index, at_n[n], marker="o", ms=3, label=n)
    ax[1].set_title(f"Pengaruh jumlah tetangga K (NDCG@{nmax})")
    ax[1].set_xlabel("K")
    ax[1].set_ylabel("NDCG")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    png = os.path.join(outdir, "grafik_ndcg.png")
    fig.savefig(png, dpi=150)
    print(f"\nGrafik disimpan: {png}")


# ----------------------------------------------------------------------------
# Self-test: bandingkan versi cepat (matriks) dengan hitungan manual (loop)
# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(0)
    nu, ni = 25, 30
    R = rng.integers(1, 6, (nu, ni)).astype(float) * (rng.random((nu, ni)) < 0.4)
    M = (R > 0).astype(float)
    assert M.sum(1).min() > 0 and M.sum(0).min() > 0
    mu_u = R.sum(1) / M.sum(1)
    mu_i = R.sum(0) / M.sum(0)

    # 1) Cosine & Pearson antar user
    Sc, Sp = sim_rating(R, M, False), sim_rating(R, M, True)
    for u in range(nu):
        for v in range(nu):
            if u == v:
                continue
            co = (M[u] > 0) & (M[v] > 0)
            if not co.any():
                assert abs(Sc[u, v]) < 1e-9 and abs(Sp[u, v]) < 1e-9
                continue
            a, b = R[u, co], R[v, co]
            dc = np.linalg.norm(a) * np.linalg.norm(b)
            assert abs(Sc[u, v] - (a @ b) / dc) < 1e-9
            a2, b2 = a - mu_u[u], b - mu_u[v]
            dp = np.linalg.norm(a2) * np.linalg.norm(b2)
            exp = (a2 @ b2) / dp if dp > 1e-12 else 0.0
            assert abs(Sp[u, v] - exp) < 1e-9, (u, v, Sp[u, v], exp)
    print("OK  similarity Cosine dan Pearson sama dengan hitungan manual")

    # 2) Prediksi user-based dan item-based (tetangga diambil dari W, top-K dicek terpisah)
    K = 5
    D_user = (R - mu_u[:, None]) * M
    D_item = (R - mu_i[None, :]) * M
    Wu = knn_weights(Sc, K)
    Pu = predict_user_based(Wu, D_user, M, mu_u)
    Si = sim_rating(R.T, M.T, True)
    Wi = knn_weights(Si, K)
    Pi = predict_item_based(Wi, D_item, M, mu_i)
    for a in range(nu):
        row = Wu.getrow(a)
        nb, sv = row.indices, row.data
        assert len(nb) == K and a not in nb
        others = np.setdiff1d(np.arange(nu), np.append(nb, a))
        assert sv.min() >= Sc[a, others].max() - 1e-12  # benar-benar top-K
        for i in range(ni):
            num = sum(s * (R[u, i] - mu_u[u]) for u, s in zip(nb, sv) if M[u, i] > 0)
            den = sum(abs(s) for u, s in zip(nb, sv) if M[u, i] > 0)
            exp = mu_u[a] + (num / den if den > EPS else 0.0)
            assert abs(Pu[a, i] - exp) < 1e-9
    for i in range(ni):
        row = Wi.getrow(i)
        nb, sv = row.indices, row.data
        for a in range(nu):
            num = sum(s * (R[a, j] - mu_i[j]) for j, s in zip(nb, sv) if M[a, j] > 0)
            den = sum(abs(s) for j, s in zip(nb, sv) if M[a, j] > 0)
            exp = mu_i[i] + (num / den if den > EPS else 0.0)
            assert abs(Pi[a, i] - exp) < 1e-9
    print("OK  prediksi Weighted Sum of Deviations (user-based dan item-based) sama dengan hitungan manual")

    # 3) NDCG
    H = rng.random((nu, ni))
    test = (rng.random((nu, ni)) < 0.15) & (M == 0)
    nm = 10
    got = ndcg_curve(H, M > 0, test, nm)
    disc = 1 / np.log2(np.arange(2, nm + 2))
    vals = []
    for u in range(nu):
        if not test[u].any():
            continue
        cand = [i for i in np.argsort(-H[u]) if M[u, i] == 0][:nm]
        hit = np.array([1.0 if test[u, i] else 0.0 for i in cand])
        vals.append(np.cumsum(hit * disc) / np.cumsum(disc))
    assert np.allclose(got, np.mean(vals, axis=0))
    print("OK  NDCG sama dengan hitungan manual")

    # 4) Bobot tiap skema berjumlah 1
    for n, w in SCHEMES.items():
        assert abs(sum(w) - 1) < 1e-12 and len(w) == 8, n
    print("OK  bobot 5 skema berjumlah 1")
    print("SELFTEST LULUS")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="ml-100k", help="folder MovieLens 100K (default: ml-100k)")
    ap.add_argument("--out", default="hasil", help="folder keluaran (default: hasil)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=None, help="jalankan hanya N fold pertama (uji cepat)")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50, 60])
    ap.add_argument("--nmax", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    os.makedirs(args.out, exist_ok=True)
    path = ensure_data(args.data)
    ratings, genre = load_data(path)
    n_users, n_items = ratings[:, 0].max() + 1, ratings[:, 1].max() + 1
    print(f"Data: {len(ratings)} rating, {n_users} user, {n_items} film, {genre.shape[1]} genre")

    rng = np.random.default_rng(args.seed)
    parts = np.array_split(rng.permutation(len(ratings)), args.folds)
    results = {}
    n_run = min(args.folds, args.max_folds or args.folds)
    for f in range(n_run):
        t0 = time.time()
        test = ratings[parts[f]]
        train = ratings[np.concatenate([parts[g] for g in range(args.folds) if g != f])]
        out = run_fold(train, test, genre, args.ks, n_users, n_items, args.nmax)
        for key, curve in out.items():
            results.setdefault(key, []).append(curve)
        print(f"Fold {f + 1}/{n_run} selesai ({time.time() - t0:.1f} detik)", flush=True)

    rows = []
    for (K, sch), curves in results.items():
        for n, v in enumerate(np.mean(curves, axis=0), 1):
            rows.append((sch, K, n, v))
    df = pd.DataFrame(rows, columns=["skema", "K", "N", "NDCG"])
    csv = os.path.join(args.out, "hasil_ndcg.csv")
    df.to_csv(csv, index=False)
    print(f"Hasil lengkap disimpan: {csv}")
    report(df, args.out, args.ks, args.nmax)


if __name__ == "__main__":
    main()
