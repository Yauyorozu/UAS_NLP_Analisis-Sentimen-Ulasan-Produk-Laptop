# LaptopSentiment AI

Aplikasi Analisis Sentimen Ulasan Produk Laptop menggunakan Algoritma Multinomial Naive Bayes dan NLP Sastrawi.

## Fitur Utama

- **Dashboard Enterprise**: Card statistik (Total Dataset, Train, Test, Akurasi, Precision, Recall, F1 Score), Grafik Distribusi Sentimen (Chart.js), dan Heatmap Confusion Matrix.
- **Manajemen Dataset**: Upload dataset CSV custom (kolom `review,sentiment`), preview dataset interaktif dengan DataTables, pagination, pencarian, dan reset ke dataset default.
- **Preprocessing NLP Step-by-Step**: Visualisasi lengkap tahapan Case Folding, Cleaning, Remove URL, Mention, Hashtag, Number, Punctuation, Whitespace Normalization, Tokenizing, Stopword Removal, Stemming (Sastrawi), dan TF-IDF.
- **Training Model Automated**: Training model Multinomial Naive Bayes dengan perbandingan data 80:20 (random_state=42), pengukuran waktu training, dan penyimpanan model joblib.
- **Evaluasi Model**: Perhitungan komprehensif Accuracy, Precision, Recall, F1 Score, Classification Report per kelas, dan visualisasi Heatmap Confusion Matrix (Seaborn/Matplotlib).
- **Prediksi Real-Time**: Form uji ulasan laptop dengan visualisasi Confidence Score %, progress bar, serta detail probabilitas kelas (Positif, Negatif, Netral).
- **Contoh Dataset**: Kumpulan contoh ulasan laptop yang dapat diuji secara langsung.
- **Halaman Tentang**: Penjelasan teori Naive Bayes, formula matematika, alur sistem, serta teknologi stack.
- **User Interface**: Tema Enterprise Cyan (`#06B6D4`), responsive Bootstrap 5, Dark Mode toggle, DataTables, SweetAlert2, dan Google Font Poppins.

## Struktur Project

```text
project/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── dataset/
│   └── laptop_review.csv
├── uploads/
├── model/
│   ├── sentiment_model.joblib
│   └── metrics.json
├── utils/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── prediction.py
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── dataset.html
│   ├── preprocessing.html
│   ├── training.html
│   ├── evaluation.html
│   ├── prediction.html
│   ├── sample_dataset.html
│   └── about.html
└── static/
    ├── css/
    │   └── style.css
    ├── js/
    │   └── main.js
    └── img/
        └── confusion_matrix.png
```

## Cara Menjalankan Aplikasi

1. **Install seluruh dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Jalankan server Flask**:
   ```bash
   python app.py
   ```

3. **Akses aplikasi di browser**:
   Buka `http://localhost:5000` di web browser Anda.
