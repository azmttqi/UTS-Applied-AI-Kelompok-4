# Soal 4 — Memperkirakan Biaya Premi Asuransi

**Notebook Colab:** [UTS_Applied_AI_Soal4_Biaya_Premi_Asuransi.ipynb](./UTS_Applied_AI_Soal4_Biaya_Premi_Asuransi.ipynb)

---

## 1. Masalah Bisnis
Perusahaan asuransi kesehatan ingin memperkirakan besar biaya medis tahunan (`charges`) nasabah baru hanya dari 6 data profil sederhana saat pendaftaran (`age`, `sex`, `bmi`, `children`, `smoker`, `region`), agar penawaran harga premi lebih tepat dan perusahaan tidak merugi.

- **Tugas Utama (Supervised — Regresi):** Memprediksi angka kontinu `charges` dalam USD.
- **Tugas Tambahan (Unsupervised — Clustering):** Mengelompokkan nasabah dengan K-Means berdasarkan `age`, `bmi`, dan `charges`.

---

## 2. Dataset & Temuan EDA
- **Sumber Data:** [`insurance.csv`](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv) (**1.338 baris, 7 kolom**).
- **Kualitas Data:**
  - *Missing value:* **0** di semua kolom.
  - *Duplikat:* Ditemukan tepat **1 baris duplikat** (indeks 195 dan 581: laki-laki 19 tahun, BMI 30,59, non-perokok, `northwest`, biaya \$1.639,56). Baris duplikat dihapus **sebelum** `train_test_split` menjadi **1.337 baris** untuk mencegah *data leakage*.
- **Distribusi Target (`charges`):**
  - **Mean (\$13.270,42)** jauh di atas **Median (\$9.382,03)**.
  - Histogram menunjukkan sebaran **menceng ke kanan (*right-skewed*)**: mayoritas nasabah berbiaya rendah–menengah, sedangkan segelintir nasabah berbiaya sangat tinggi (hingga \$63.770) menarik rata-rata ke atas.

![Distribusi Biaya Premi Asuransi](gambar/histogram_charges.png)

- **Pengaruh Kolom `smoker`:**
  - Rata-rata biaya perokok (**\$32.050**) hampir **4 kali lipat** non-perokok (**\$8.434**).
  - Pada *scatter plot* `bmi` vs `charges`, perokok dengan obesitas (`bmi >= 30`) melonjak tajam ke kisaran rata-rata **\$41.558**, sedangkan pada non-perokok kenaikan BMI tidak memicu lonjakan drastis.

![Hubungan BMI vs Charges Berdasarkan Status Perokok](gambar/scatter_bmi_smoker.png)

---

## 3. Persiapan Data (Anti-Data Leakage)
1. Menghapus 1 baris duplikat sebelum split (`1.337` baris bersih).
2. Membagi data **80% Train** dan **20% Test** (`train_test_split`, `random_state=42`).
3. Membungkus seluruh prapemrosesan dalam `ColumnTransformer` + `Pipeline`:
   - Numerik (`age`, `bmi`, `children`): `SimpleImputer(strategy='median')` + `StandardScaler()`.
   - Kategorikal (`sex`, `smoker`, `region`): `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')`.

---

## 4. Pemodelan Regresi, 5-Fold CV, & Pertimbangan Transformasi Log
Kita membandingkan 3 model di dalam `Pipeline` menggunakan **5-Fold Cross-Validation** hanya pada data latih:
- **Baseline:** `DecisionTreeRegressor(max_depth=4)`
- **Model 2:** `RandomForestRegressor(n_estimators=100, max_depth=6)`
- **Model 3:** `XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05)`

**Hasil Utama:**
- **XGBoost** (dan Random Forest) **sedikit lebih baik** daripada *baseline* Decision Tree (selisih RMSE sekitar \$200 atau ~4%).
- **Uji Transformasi Log (`np.log1p` via `TransformedTargetRegressor` di 5-Fold CV data latih):**
  - Target Asli menghasilkan **RMSE lebih rendah** (\$4.585 vs \$4.649 pada Target Log), meskipun Target Log sedikit lebih unggul di MAE.
  - Karena bisnis asuransi menghindari kesalahan prediksi besar (*big misses*), dipilih **XGBoost (Target Asli)** sebagai model final.

---

## 5. Evaluasi Akhir (MAE vs RMSE) & Investigasi Prediksi Meleset
- Nilai **RMSE jauh lebih besar daripada MAE** karena RMSE mengkuadratkan error sehingga beberapa prediksi yang meleset jauh dihukum sangat berat.
- **Kelompok yang paling sering meleset jauh:** **Non-perokok berbiaya di atas \$15.000** (14 orang di data uji) memiliki rata-rata error **\$12.657**, jauh di atas kelompok lain. Hal ini wajar karena dataset hanya mencatat 6 profil dasar dan tidak mencakup riwayat penyakit kronis, operasi mendadak, atau kecelakaan.

---

## 6. Segmentasi Nasabah dengan K-Means (`age`, `bmi`, `charges`)
- **Preprocessing K-Means:** `np.log1p` pada `charges` (karena *skewed*) + `StandardScaler` pada ketiga kolom agar `charges` tidak mendominasi perhitungan jarak.
- **Pemilihan `K = 4` (Elbow Method):** Inertia selalu turun saat `K` ditambah, sehingga tidak dipilih `K` dengan inertia terkecil. Penurunan mulai melandai di sekitar `K = 4`, dan 4 segmen masih mudah ditindaklanjuti oleh tim bisnis.

![Elbow Method K-Means](gambar/elbow_kmeans.png)
![Segmentasi Nasabah K-Means](gambar/cluster_kmeans.png)

| Segmen | Profil Rata-rata (Nilai Asli) | Rekomendasi Aksi Bisnis |
| :--- | :--- | :--- |
| **1. Muda Non-Perokok** | 26 tahun, \$3.417 | Premi kompetitif, bonus tanpa klaim |
| **2. Senior BMI Lebih Rendah** | 49 tahun, BMI 26, \$12.787 | Program *check-up* rutin |
| **3. Senior Obesitas** | 51 tahun, BMI 37, \$18.116 | Program penurunan berat badan (*wellness*) |
| **4. Muda Perokok** | 28 tahun, 77% perokok, \$27.011 | Premi berbasis risiko, program berhenti merokok |

---

## 7. Kesimpulan
Model regresi **XGBoost** di dalam `Pipeline` mampu memprediksi biaya premi asuransi secara stabil tanpa *overfitting*, dengan `smoker` (dan interaksinya dengan `bmi >= 30`) sebagai faktor dominan. Untuk menurunkan RMSE pada kelompok non-perokok berbiaya tinggi di masa depan, perusahaan disarankan menambahkan fitur riwayat medis dasar pada formulir pendaftaran nasabah baru.
