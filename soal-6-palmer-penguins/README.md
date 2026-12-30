# Soal 6 — Mengelompokkan Spesies Pinguin (Palmer Penguins)

*(Folder ini disiapkan untuk pengerjaan Soal Nomor 6 — silakan tambahkan file `.ipynb` dan lengkapi hasil analisis di bawah ini)*

---

## 1. Masalah Bisnis
Tim peneliti lapangan mengumpulkan ukuran tubuh pinguin tanpa selalu sempat mencatat spesiesnya. Mereka ingin mengetahui apakah data ukuran tubuh saja sudah cukup untuk memisahkan pinguin ke kelompok yang masuk akal.

- **Sumber Data:** [`penguins.csv`](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv) (**344 baris, 7 kolom**).
- **Bagian 1 (Utama — Unsupervised):** Clustering K-Means tanpa label berdasarkan ukuran tubuh.
- **Bagian 2 (Supervised):** Klasifikasi `species` (`Adelie`, `Gentoo`, `Chinstrap`).

---

## 2. Checklist Wajib Soal 6
- [ ] Tangani *missing value* di 4 kolom ukuran tubuh dan di kolom `sex`.
- [ ] Tunjukkan perbandingan hasil K-Means **sebelum vs sesudah scaling** (satuan milimeter vs gram berbeda jauh).
- [ ] Pilih `K` dengan **Elbow Method**, lalu bandingkan isi cluster dengan kolom `species` menggunakan `pd.crosstab` dan jelaskan kecocokannya.
- [ ] Untuk klasifikasi, bandingkan **Decision Tree** dan **Random Forest** dengan **5-Fold Cross-Validation**, serta jelaskan mengapa cross-validation penting pada data berukuran kecil (344 baris).
