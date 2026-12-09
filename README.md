# FaceDetect CNN

Aplikasi web untuk **deteksi wajah berbasis CNN** yang berjalan sepenuhnya di browser.
Model berjalan lewat [face-api](https://github.com/vladmandic/face-api) + TensorFlow.js —
tidak ada gambar yang diunggah ke server, tidak ada backend, tidak ada akun.

Tiga mode: **Foto** (satu gambar), **Kamera** (real-time), dan **Banyak foto** (antrean batch).
Ditambah **pengenalan wajah**: daftarkan orang sekali, lalu cocokkan wajah di foto berikutnya
berikut nama dan tingkat kemiripan.

---

## Menjalankan

Prasyarat: **Node.js 20+** dan npm.

```bash
npm install       # pasang dependensi (React, Vite, face-api)
npm run dev       # server pengembangan di http://localhost:3000
```

Perintah lain:

| Perintah          | Keterangan                                              |
| ----------------- | ------------------------------------------------------- |
| `npm run dev`     | Vite dev server, port **3000** (strict)                 |
| `npm run build`   | Typecheck (`tsc --noEmit`) lalu bundel produksi ke `dist/` |
| `npm run preview` | Menyajikan hasil build `dist/`                          |

Catatan:

- **Kamera** hanya aktif pada `localhost` atau HTTPS (kebijakan keamanan peramban). Di `http://IP-LAN` tombol kamera akan menampilkan pesan bahwa kamera tidak dapat dibuka.
- Bobot dimuat seperlunya dari `public/models`: saat pertama dibuka hanya detektor yang dipilih (SSD ±5,6 MB, Tiny ±0,2 MB); landmark (±0,4 MB) dan pengenalan (±6,4 MB) menyusul saat fiturnya dipakai, jadi total ±12 MB bila semuanya dipakai. Semua berkas disimpan di cache peramban.
- Semua inferensi memakai backend **WebGL** TensorFlow.js. Tanpa akselerasi GPU (mis. VM/WebGL software), deteksi bisa 10–20× lebih lambat — di mesin tanpa GPU satu lintasan 416×416 bisa makan ~2 detik.

---

## Model yang dipakai

Semua bobot ada di `public/models/` (total ±13 MB) dengan lisensi mengikuti paket
`@vladmandic/face-api` 1.7.15. Aplikasi memuatnya secara lokal, bukan dari CDN.

| Berkas                            | Ukuran | Fungsi |
| --------------------------------- | ------ | ------ |
| `ssd_mobilenetv1_model.bin`       | 5,4 MB | **Detektor utama.** SSD MobileNet v1, CNN satu tahap dengan 5 lapisan prediksi pada skala berbeda. Input tetap 416×416. Paling stabil untuk foto kelompok dan wajah miring. |
| `tiny_face_detector_model.bin`    | 189 KB | **Detektor cepat.** CNN MobileNet ringan. Cocok untuk kamera/real-time dan perangkat lemah. Resolusi input dapat diatur (128–640). |
| `face_landmark_68_model.bin`      | 348 KB | **Landmark 68 titik**: posisi rahang, alis, mata, hidung, bibir tiap wajah. |
| `face_recognition_model.bin`      | 6,1 MB | **Descriptor 128-D** untuk pengenalan wajah (pencocokan identitas). |

Catatan: paket face-api versi ini **tidak** menyertakan MTCNN, jadi pilihan detektor hanya
SSD MobileNet v1 dan Tiny Face Detector. Akurasi wajah kecil dicapai lewat pemindaian ubin
(bukan lewat pilihan model).

### Cara akurasi dijaga

- **Pemindaian detail (multi-ubin).** Foto dipindai sekali secara utuh, lalu dipecah menjadi
  ubin persegi 1128 px (jika foto lebih besar) yang diproses dengan downscale 1128/416 ≈ 2,7×.
  Ini menjaga wajah kecil di foto resolusi tinggi tetap terdeteksi.
- **NMS (Non-Maximum Suppression).** Hasil dari semua lintasan digabung; kotak yang tumpang
  tindih (IoU > 0,35) dibuang, menyisakan deteksi skor tertinggi.
- **Ambang keyakinan** dan **jumlah wajah maksimum** dapat diatur, plus tiga preset siap pakai.

---

## Fitur

### 1. Deteksi di foto

- Klik, seret-lepas, atau tempel gambar dengan <kbd>Ctrl</kbd>+<kbd>V</kbd> (JPG/PNG/WebP/GIF).
- Deteksi berjalan otomatis; mengubah parameter akan menjalankan ulang deteksi (di-debounce 280 ms).
- Overlay: kotak bersudut, label skor, dan 68 titik landmark (masing-masing bisa disembunyikan).
- Galeri potongan wajah; klik satu potongan untuk menyorotnya di gambar.
- **Unduh PNG** beranotasi pada resolusi asli.
- Statistik: jumlah wajah, waktu proses (ms), dan jumlah lintasan.

### 2. Kamera (real-time)

- `getUserMedia` + loop `requestAnimationFrame`, dibatasi ±5 deteksi/detik.
- Tanpa multi-ubin dan tanpa lintasan ganda agar tetap responsif.
- Video ditampilkan bercermin; kotak deteksi ikut dicerminkan.

### 3. Banyak foto sekaligus (batch)

- Pilih banyak berkas sekaligus atau jatuhkan >1 gambar; antrean diproses **berurutan**.
- Progress dua tingkat: posisi foto (`Memproses 2/3`) dan ubin per foto (`ubin 3/5`), plus bar persen.
- Ringkasan per foto: thumbnail, nama berkas, waktu, jumlah lintasan, dan **jumlah wajah**.
  Jika pengenalan aktif, nama orang yang dikenali ikut tampil.
- **Unduh semua (n)**: menyimpan satu PNG beranotasi per foto (`deteksi-<namafile>.png`).
- **Proses ulang** menjalankan ulang seluruh antrean dengan pengaturan terkini; **Kosongkan** membersihkan antrean.

### 4. Pengenalan wajah

- Pilih satu wajah di galeri → isi nama → **Daftarkan**. Wajah itu disimpan sebagai
  descriptor 128-D untuk orang tersebut.
- Mendaftarkan **nama yang sama** lagi akan menambah sampel (bukan duplikat) — disarankan
  2–3 sampel per orang dari sudut/pose berbeda agar lebih tahan variasi.
- Foto berikutnya otomatis dicocokkan: label kanvas jadi dua baris (skor deteksi + nama dan
  kemiripan), dan setiap potongan di galeri menampilkan `Ani · 91%` atau `Tidak dikenal`.
- Daftar orang disimpan di **localStorage** peramban dengan kunci `facedetect.people.v1`.
  Menghapus data situs di peramban akan menghapus daftar ini — pakai **Ekspor JSON** sebagai cadangan.
- **Ekspor JSON** mengunduh `wajah-terdaftar-YYYY-MM-DD.json` berisi nama + descriptor (tanpa gambar).
  **Impor JSON** menggabungkan berkas itu ke daftar sekarang: nama baru ditambahkan, nama yang sama
  hanya ditambah sampelnya, dan sampel yang identik dilewati. Berguna untuk pindah perangkat
  atau memulihkan setelah data peramban dibersihkan.
- Panel **Orang terdaftar** mendukung hapus per orang dan pengaturan ambang kemiripan.

---

## Mengatur ambang kemiripan

Panel **Orang terdaftar → Ambang kemiripan** (rentang 40–90%, bawaan **60%**).

Cara kerjanya:

- Setiap wajah diubah menjadi descriptor 128 angka. Kemiripan dua wajah dihitung dari
  jarak Euclidean descriptor: `kemiripan = (1 − jarak) × 100%`.
- Sebuah wajah dilabeli sebagai orang X bila kemiripan terhadap salah satu sampel X
  **≥ ambang**. Ambang 60% berarti jarak descriptor ≤ 0,40.
- Kandidat terbaik selalu dipilih (jarak terkecil), tapi hanya diberi nama jika lolos ambang;
  selain itu ditampilkan **Tidak dikenal**.

Panduan penyetelan:

| Gejala | Tindakan |
| ------ | -------- |
| Orang yang sama sering muncul sebagai "Tidak dikenal" (beda foto/pencahayaan/pose) | **Turunkan** ambang ke 50–55% |
| Orang berbeda salah dikenali sebagai orang terdaftar | **Naikkan** ambang ke 65–70% |
| Ingin sangat ketat (hampir hanya wajah identik) | 80–90% |

Panel juga menampilkan **kemiripan tertinggi antar orang berbeda**, supaya ambang tidak perlu ditebak:

- `Kemiripan tertinggi antar orang berbeda: 39% (Ani – Budi). Ambang 60% aman di atasnya.`
- Bila angkanya menyentuh ambang, baris berubah menjadi peringatan kuning dan menyarankan ambang
  di atas nilai tersebut — tanda dua orang terdaftar masih terlalu mirip untuk ambang sekarang.
- Baris ini muncul bila ada minimal dua orang terdaftar.

Tips:

- Daftarkan wajah yang jelas, tidak terlalu kecil, dan tidak terhalang. Descriptor dari wajah
  kecil di tepi ubin pemindaian kurang andal.
- Ambang berlaku saat *pencocokan* (render), jadi mengubah slider langsung memperbarui label
  tanpa perlu deteksi ulang.
- Pengenalan hanya berjalan bila toggle **Pengenalan wajah** di panel **Mesin CNN** aktif
  (descriptor tidak dihitung jika toggle mati — preset **Cepat** mematikannya).

---

## Preset parameter

| Preset | Mesin | Ambang keyakinan | Maks wajah | Pemindaian detail | Landmark | Pengenalan |
| ------ | ----- | ---------------- | ---------- | ----------------- | -------- | ---------- |
| Akurasi maks | SSD MobileNet v1 | 0,35 | 64 | on | on | on |
| Seimbang (bawaan) | SSD MobileNet v1 | 0,45 | 32 | on | on | on |
| Cepat | Tiny Face Detector | 0,50 | 16 | off | off | off |

Preset hanya mengubah parameter yang tercantum; setelah itu setiap penggeser dapat diatur bebas.

---

## Struktur proyek

```
public/models/          bobot model (dimuat lokal oleh face-api)
src/
  App.tsx               orkestrasi: mode foto/kamera/batch, overlay, ekspor, antrean
  components/
    Controls.tsx        panel mesin CNN, preset, slider parameter
    People.tsx          panel orang terdaftar + ambang kemiripan
    FaceGallery.tsx     galeri potongan wajah + identitas
    RangeField.tsx      slider berlabel (dipakai Controls & People)
    Switch.tsx          switch + baris toggle (dipakai Controls & App)
  lib/
    faceEngine.ts       muat model, opsi detektor, perencanaan lintasan/ubin, NMS, descriptor
    draw.ts             menggambar kotak, label dua baris, dan landmark ke kanvas
    people.ts           penyimpanan orang (localStorage), jarak descriptor, pencocokan
  styles.css
```

---

## Privasi & keterbatasan

- **Privasi:** gambar dan descriptor tidak pernah dikirim ke jaringan; semuanya diproses di peramban.
  Yang tersimpan permanen hanyalah daftar orang (nama + descriptor) di localStorage.
- **Bukan tolok ukur akurasi:** angka pada UI adalah skor keyakinan model, bukan akurasi
  terkalibrasi. Tidak ada evaluasi pada dataset berlabel di repo ini.
- **Pengenalan, bukan verifikasi keamanan:** descriptor face-api cukup baik untuk pengelompokan
  foto pribadi, tetapi tidak dirancang untuk otentikasi/keamanan.
- **Performa** sangat bergantung pada GPU. Di mesin tanpa akselerasi WebGL, gunakan preset
  **Cepat** atau matikan **Pemindaian detail**.
