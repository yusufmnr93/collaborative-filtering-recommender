# Reproduksi Hybrid User-based dan Item-based CF (MovieLens 100K)

Reproduksi paper:

> Fitriyeh, F., Haqqi, N., Choiriyah, L. M., Ifada, N. (2024). *Dampak pembobotan pada metode hybrid user-based dan item-based untuk sistem rekomendasi film*. CoSciTech Vol. 5 No. 3, hal. 516-525. DOI: [10.37859/coscitech.v5i3.7637](https://doi.org/10.37859/coscitech.v5i3.7637)

Folder ini terpisah dari proyek lain di repo ini.

## Isi

| Berkas | Keterangan |
|---|---|
| `reproduksi_hybrid_cf.py` | Kode reproduksi, lengkap dengan `--selftest` |
| `Reproduksi_Hybrid_CF.ipynb` | Versi notebook untuk Google Colab |
| `hasil/hasil_ndcg.csv` | NDCG tiap skema, K, dan N (rata-rata 5 fold) |
| `ml-100k/` | Dataset MovieLens 100K (`u.data`, `u.item`, `u.genre`, dst.) |
| `hasil/grafik_ndcg.png`, `hasil/grafik_slide.png` | Grafik hasil |

## Dataset

MovieLens 100K dari [GroupLens](https://grouplens.org/datasets/movielens/100k/) (100.000 rating, 943 user, 1.682 film, 19 genre). Salinan lengkap dataset ada di folder `ml-100k/` (termasuk `README` GroupLens yang memuat ketentuan pemakaian), jadi skrip langsung jalan tanpa mengunduh. Sumber asli tetap GroupLens; isinya sudah dicocokkan dengan versi resmi (rata-rata rating 3,52986).

## Menjalankan

```bash
pip install numpy pandas scipy matplotlib
python reproduksi_hybrid_cf.py --selftest   # cek rumus vs hitungan manual
python reproduksi_hybrid_cf.py              # penuh: 5 fold, K = 5..60 (sekitar 1 menit)
```

## Ringkasan hasil (K = 5)

- K = 5 terbaik untuk kelima skema bobot, sama dengan paper.
- Skema dominan user-based (LDUB, SDUB) paling baik, skema dominan item-based (LDIB, SDIB) paling rendah, sama dengan paper.
- Titik pergantian skema terbaik berbeda dari paper (LDUB unggul sampai N = 10, SDUB sesudahnya; Setara tidak pernah unggul).

## Asumsi (tidak dijelaskan paper)

Fold acak pada seluruh rating (seed 42); film relevan = ada di data uji user; matriks genre dipakai untuk mencari tetangga; tanpa tetangga yang bisa dipakai, prediksi = rata-rata user atau film; suku ke-7 pada Persamaan 7 paper (tertulis IRC) dipakai sebagai IGC.
