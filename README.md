# LFW Face Verification System

Proyek ini adalah implementasi verifikasi wajah (*face verification*) berbasis Siamese Network menggunakan arsitektur **ResNet18** (pre-trained di ImageNet) dan **Contrastive Loss**. Model dilatih menggunakan subset dari dataset **Labeled Faces in the Wild (LFW)** dan dideploy menggunakan antarmuka web interaktif **Streamlit**.

---

## Solusi Engineering yang Diterapkan

Proyek ini telah dioptimalkan untuk mengatasi beberapa masalah umum dalam pelatihan model visi:

### 1. Mengatasi I/O Bottleneck dengan RAM Caching
Membaca gambar berulang kali dari disk saat membuat pasangan (*pairs*) memicu performa GPU yang lambat karena CPU sibuk melakukan pembacaan disk. 
* **Solusi:** Dataset dimodifikasi untuk menyimpan gambar yang telah di-resize (224x224) ke dalam cache RAM dalam format *numpy array uint8* (~150KB per gambar). Ini memotong waktu tunggu transfer data GPU secara signifikan.

### 2. Mencegah Catastrophic Forgetting dengan Transfer Learning
Melatih seluruh parameter ResNet18 dengan data wajah yang sedikit akan merusak fitur visual umum (garis, mata, bentuk wajah) yang sudah dipelajari model sebelumnya pada ImageNet.
* **Solusi:** Membekukan (*freeze*) bobot backbone ResNet18 dan hanya melatih layer linear akhir (`fc`) untuk memproyeksikan fitur wajah ke dalam dimensi 128.

### 3. Normalisasi L2 untuk Stabilitas Loss
Tanpa pembatasan, panjang vektor embedding wajah dapat membesar tanpa batas selama latihan, membuat fungsi Contrastive Loss tidak stabil.
* **Solusi:** Menerapkan normalisasi L2 pada output embedding sehingga semua wajah dipetakan ke dalam bola unit (panjang vektor = 1.0). Ini membuat konvergensi loss menjadi jauh lebih konsisten.

### 4. Data Augmentation & Normalisasi ImageNet
Melatih model AI pada dataset kecil berisiko tinggi membuat model hanya menghafal gambar tertentu (*overfitting*).
* **Solusi:** Menerapkan teknik manipulasi gambar acak (*horizontal flip* & *color jitter*) pada data training. Data juga dinormalisasi menggunakan statistik `mean` & `std` dari ImageNet agar selaras dengan kemampuan ekstraksi fitur visual bawaan pabrik ResNet18.

---

## Struktur Direktori

```text
├── app.py                  # Aplikasi web interaktif Streamlit
├── requirements.txt        # Daftar dependensi proyek
├── .gitignore              # Penyaringan berkas Git
├── README.md               # Dokumentasi proyek
├── src/
│   ├── model.py            # Definisi model ResNet18 + L2 Normalization + GPU Batching
│   ├── dataset.py          # Definisi LFWDataset dengan Cache RAM
│   ├── dataloader.py       # Pengaturan DataLoader (num_workers, pin_memory)
│   ├── losses.py           # Fungsi Contrastive Loss
│   ├── prepare_dataset.py  # Skrip split data & pembatasan bias (maks 15 pasang/orang)
│   ├── train.py            # Skrip latih model (Transfer Learning)
│   └── evaluate.py         # Skrip uji metrik performa (Accuracy, EER, ROC-AUC)
└── tests/
    ├── test_model.py       # Uji output embedding model & L2 norm
    ├── test_dataset.py     # Uji kebenaran LFWDataset load & output
    └── test_dataloader.py  # Uji batching data & label pada DataLoader
```

---

## Panduan Penggunaan

### 1. Instalasi
Pastikan virtual environment telah aktif, kemudian jalankan:
```bash
pip install -r requirements.txt
```
*Catatan untuk pengguna GPU RTX 50-series (Blackwell): Gunakan instalasi CUDA 12.8+ agar driver GPU terdeteksi dengan benar:*
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
```

### 2. Persiapan Data
Gunakan perintah ini untuk membagi dataset secara person-level (menghindari kebocoran data) dan membuat pasangan latih/uji:
```bash
python src/prepare_dataset.py
```

### 3. Pelatihan Model
Jalankan training model selama 10 epoch:
```bash
python src/train.py
```

### 4. Evaluasi Model
Gunakan skrip evaluasi untuk mencari nilai ambang batas terbaik (*Optimal Threshold*) dan menguji performa model:
```bash
python src/evaluate.py
```

### 5. Menjalankan Aplikasi Web
Jalankan antarmuka Streamlit:
```bash
python -m streamlit run app.py
```

---

## Hasil Evaluasi Model (10 Epochs)

*Catatan: Selama training 10 epoch dengan Augmentasi & Normalisasi, checkpoint model terbaik otomatis terselamatkan pada **Epoch 6** (Val Loss terendah: `0.1680`) untuk menghindari overfitting.*

Berikut perbandingan performa model sebelum dan sesudah optimasi transfer learning, pembersihan dataset, data augmentasi, serta normalisasi ImageNet:

| Metrik | Sebelum Optimasi | Setelah Optimasi | Perubahan |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 68.10% | **78.23%** | **+10.13%** 📈 |
| **Precision** | 63.07% | **81.83%** | **+18.76%** 🚀 |
| **ROC-AUC** | 74.74% | **86.34%** | **+11.60%** 📈 |
| **EER (Error Rate)** | 31.29% | **22.17%** | **-9.12%** 📉 |
| **Optimal Threshold** | 0.6364 | **0.4545** | Lebih Seimbang |