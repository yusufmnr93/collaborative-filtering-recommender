# Pengembangan Sistem Rekomendasi Produk Berdasarkan Riwayat Transaksi Pelanggan Menggunakan Collaborative Filtering

Paper, dataset simulasi, kode eksperimen, dan notebook untuk penelitian rekomendasi produk berbasis
Collaborative Filtering (User-CF, Item-CF, SVD) dibandingkan dengan pembanding Popularitas, Acak, dan Oracle.

> **Catatan:** dataset bersifat **sintetis**. Pola pelanggan serupa ditanamkan oleh pembangkit data, sehingga hasil
> tidak membuktikan kinerja pada data transaksi nyata.

## Isi repo

| Berkas / folder | Keterangan |
|---|---|
| `paper/Laporan_Rekomendasi_Produk_CF.pdf` / `.docx` | Paper (format IMRAD) |
| `data/dataset_transaksi_pelanggan.csv` | Dataset utama: 1.000 transaksi, 100 pelanggan, 60 produk (2025) |
| `data/kamus_data.csv` | Deskripsi variabel dan tipe data |
| `data/katalog_produk.csv` | Katalog 60 produk dalam 6 kategori |
| `data/kunci_segmen_laten.csv` | Segmen laten pelanggan dari pembangkit data (tidak dipakai model) |
| `Eksperimen_Rekomendasi_CF.ipynb` | Notebook Google Colab yang dapat dijalankan |
| `generate_dataset.py` | Pembangkit dataset simulasi (seed 42) |
| `run_experiment.py` | Eksperimen lengkap: tuning, evaluasi, ketahanan 30 dataset, sensitivitas |
| `make_figures.py`, `make_notebook.py` | Pembuat gambar paper dan notebook |
| `results/`, `figures/` | Keluaran eksperimen dan gambar |

## Menjalankan

Cara termudah: buka `Eksperimen_Rekomendasi_CF.ipynb` di Google Colab, lalu *Runtime → Run all*.

Secara lokal (Python 3, NumPy, pandas, SciPy, matplotlib):

```bash
python generate_dataset.py      # membuat data/*.csv
python run_experiment.py        # menulis results/ (memakan beberapa menit)
python make_figures.py          # membuat figures/
```

## Metode singkat

- Pemisahan kronologis: latih awal Jan–Jun, validasi Jul–Sep (memilih hiperparameter), latih akhir Jan–Sep, uji Okt–Des 2025.
- Metrik: Precision, Recall, HitRate, NDCG@K, dan cakupan katalog; selang kepercayaan 95% dengan bootstrap pelanggan.
- Ketahanan: 30 dataset hasil pembangkitan ulang, variasi kepadatan data (1.000/2.000/4.000 transaksi), dan variasi daya tarik umum produk.
