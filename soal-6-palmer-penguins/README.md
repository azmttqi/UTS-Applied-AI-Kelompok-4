# Mengelompokkan Spesies Pinguin (UTS Applied Artificial Intelligence, Soal 6)

| Nama | NIM |
| :--- | :--- |
| Muhammad Akmal Syarif | 241572010004 |
| Rafly Ariel Hidayat | 241572010019 |
| Azmi Ittaqi Hammami | 241572010007 |
| Aisyah | 241572010003 |

Notebook: [pengelompokan_penguins_uts_revisi.ipynb](pengelompokan_penguins_uts_revisi.ipynb)

## 1. Masalah Bisnis
Tim peneliti lapangan mengumpulkan ukuran tubuh pinguin tanpa selalu sempat mencatat spesiesnya. Apakah ukuran tubuh saja cukup untuk memisahkan pinguin ke kelompok yang masuk akal?

- Bagian utama: clustering tanpa label (K-Means).
- Bagian kedua: klasifikasi spesies (Decision Tree vs Random Forest).

## 2. Data
[penguins.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv) dari seaborn-data: 344 baris, 7 kolom.
Fitur: `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`. Label: `species`.

## 3. Eksplorasi Data
Adelie 152, Gentoo 124, Chinstrap 68. Tidak ada baris duplikat.

![Sebaran ukuran tubuh per spesies](gambar/sebaran.png)

## 4. Pembersihan Data
- 2 baris kosong di keempat ukuran tubuh dihapus (tersisa 342 baris).
- 9 baris yang hanya kosong di `sex` dipertahankan dan diisi `UNKNOWN`, karena `sex` bukan fitur model.
- `StandardScaler` dipakai karena satuan milimeter dan gram berbeda jauh.

## 5. Clustering K-Means
Sebelum scaling, hasil didominasi `body_mass_g` sehingga Adelie dan Chinstrap bercampur. Sesudah scaling, 313 dari 342 pinguin berada di cluster yang sesuai mayoritas spesiesnya.

K = 3 dipilih dengan elbow method: setelah K = 3 penurunan inertia melandai.

![Elbow method](gambar/elbow.png)
![Hasil cluster](gambar/cluster.png)
![Crosstab cluster dan spesies](gambar/crosstab.png)

| Segmen | Mayoritas | Paruh panjang (mm) | Paruh tebal (mm) | Sirip (mm) | Berat (g) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Badan besar, sirip panjang | Gentoo (123 dari 123) | 47,50 | 14,98 | 217,19 | 5076 |
| Paruh pendek, badan lebih kecil | Adelie (127 dari 132) | 38,21 | 18,11 | 188,40 | 3585 |
| Paruh panjang dan tebal | Chinstrap (63 dari 87) | 47,53 | 18,76 | 196,90 | 3902 |

## 6. Klasifikasi dan Evaluasi
Data hanya 342 baris, jadi dipakai 5-fold stratified cross-validation agar penilaian tidak bergantung pada satu pembagian data.

| Model | Mean accuracy | Std |
| :--- | ---: | ---: |
| Decision Tree | 0,9620 | 0,0272 |
| Random Forest | 0,9796 | 0,0148 |

Precision, recall, dan F1 (prediksi out-of-fold):

| Spesies | DT precision | DT recall | DT F1 | RF precision | RF recall | RF F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adelie | 0,948 | 0,967 | 0,957 | 0,974 | 0,980 | 0,977 |
| Chinstrap | 0,938 | 0,897 | 0,917 | 0,970 | 0,941 | 0,955 |
| Gentoo | 0,992 | 0,992 | 0,992 | 0,992 | 1,000 | 0,996 |

![Akurasi](gambar/akurasi.png)
![Confusion matrix](gambar/confusion_matrix.png)

## 7. Kesimpulan
- Ukuran tubuh saja cukup baik untuk mengelompokkan pinguin, terutama memisahkan Gentoo. Adelie dan Chinstrap masih sedikit tumpang tindih.
- Random Forest sedikit lebih baik dan lebih stabil daripada Decision Tree.
- Hasil clustering tanpa label sebaiknya tetap diverifikasi di lapangan.

## Cara Menjalankan
Buka notebook di Google Colab, lalu pilih **Runtime → Run all**.
