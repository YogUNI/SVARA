# SVARA — Dokumen Sumber Presentasi & NotebookLM (Terverifikasi 100% dari Log Eksperimen)

> **Catatan Sumber Kebenaran**: Seluruh angka, metrik, konfigurasi, dan hasil pengujian pada dokumen ini diambil langsung dari artefak log resmi di repositori `YogUNI/SVARA` (`reports/`, `models/`, `notebooks/04_hardened_acoustic_anchor_training.ipynb`). Tidak ada angka yang direkayasa.

---

## 1. Identitas & Konteks Proyek
* **Nama Proyek**: **SVARA** (*Smart Voice Assistant for Residential Automation*)
* **Institusi**: Universitas Mercu Buana — Program Studi Teknik Informatika (Tugas Besar Deep Learning)
* **Tim Pengembang**:
  * **Yoga Gusti Rachmadi**: Lead Machine Learning Engineer, Arsitektur Model, Training, Kuantisasi ONNX, Backend FastAPI, Frontend React + Three.js 3D Walkthrough.
  * **Haikal**: Acoustic Data Engineer (124 rekaman suara manusia asli), QA Web Demo & 3D Testing, Field Testing, Dokumentasi Awal & Video Demo.
* **Repositori GitHub**: `https://github.com/YogUNI/SVARA` (branch `main`)
* **Paper Rujukan Utama**: Lugosch et al. (2019), *"Speech Model Pre-training for End-to-End Spoken Language Understanding"* (Interspeech 2019), dan Baevski et al. (2020), *wav2vec 2.0* (NeurIPS 2020).

---

## 2. Masalah Nyata & Mengapa Pendekatan Lama Tidak Cukup
1. **Kelemahan Sistem Suara Tradisional (*Cascaded ASR $\rightarrow$ NLU*)**:
   * Tahap 1 (*ASR*) mengubah suara menjadi teks, lalu Tahap 2 (*NLU*) menebak maksud dari teks tersebut.
   * **Efek Domino Galat (*Error Propagation*)**: Jika ASR salah mendengar satu kata akibat derau kipas angin atau logat lokal, NLU ikut salah fatal.
   * **Latensi Ganda & Boros Memori**: Harus menjalankan 2 model berat sekaligus dan sering bergantung pada *cloud server* (risiko privasi percakapan di rumah).
2. **Kelemahan Benchmark Standar *Fluent Speech Commands* (FSC)**:
   * Audit dataset FSC asli (`reports/data_audit.json`) membuktikan terdapat 30.043 klip audio (Train 23.132, Valid 3.118, Test 3.793) dan **100% kalimat uji pada Split A ternyata muncul di data latih** (*248 dari 248 frasa unik tumpang tindih*).
   * Artinya: model konvensional dengan akurasi ~99% di Split A sering kali hanya **menghafal kalimat**, bukan benar-benar memahami makna perintah suara.
   * Selain itu, FSC asli hanya berbahasa Inggris bersih (penutur US/Canada), sedangkan pengguna di Indonesia berbicara secara kolokial/santai/gaul (*"idupin lampu dong"*, *"matiin musik ya"*).

---

## 3. Solusi & Arsitektur SVARA (*End-to-End SLU*)
SVARA memetakan gelombang audio mentah 16 kHz **langsung** menjadi struktur perintah rumah pintar tanpa tahap transkripsi teks perantara:
$$\text{Audio Waveform (16 kHz Mono)} \rightarrow \text{Wav2Vec 2.0 Encoder} \rightarrow \text{3-Head Classifier} \rightarrow (\text{action}, \text{object}, \text{location})$$

* **Backbone**: `facebook/wav2vec2-base` (~94,41 juta parameter: CNN feature extractor beku + 12 Transformer layers, hidden dimension 768 + Masked Mean Pooling).
* **3 Kepala Klasifikasi Terisolasi (*Decoupled Slot Heads*)**:
  1. **Action Head** (6 kelas): `activate`, `deactivate`, `increase`, `decrease`, `bring`, `change language`.
  2. **Object Head** (14 kelas): `lights`, `lamp`, `heat`, `music`, `volume`, `juice`, `shoes`, `socks`, `newspaper`, `Chinese`, `English`, `German`, `Korean`, `none`.
  3. **Location Head** (4 kelas): `bedroom`, `kitchen`, `washroom`, `none`.
* **Total Intent Kanonikal**: **31 kombinasi intent valid** lintas 5 domain rumah pintar (*Lighting, Climate, Media & Audio, Appliances/Robot Butler, System Language*).
* **Hygiene Sinyal & Anti-Clipping** (`reports/phase11_signal_hygiene_parity_audit.json`):
  * 16.000 Hz mono, maks 5,0 detik (80.000 sampel).
  * Normalisasi RMS ke **-20,0 dBFS**, filter bandpass **[80, 7500] Hz**.
  * *Voice Activity Detection* (VAD): start `-32 dBFS`, stop `-48 dBFS` dengan **post-speech padding 250 ms (4.000 sampel)** agar akhir kata yang pelan tidak terpotong.
  * **Single Source of Truth**: Preprocessing training dan backend serving memakai fungsi yang sama persis (`src/svara/data/audio.py`) sehingga selisih format array vs PCM16 hanya `0,000274`.

---

## 4. Rekayasa Dataset & Audit Nol Kebocoran (*Zero Data Leakage*)
Untuk menguji generalisasi secara jujur (*honest evaluation*), SVARA membangun korpus **Balanced Bilingual 24K** (`reports/bilingual_dataset_integration_summary.json` & `reports/zero_data_leakage_audit.json`):
* **Total Data**: **24.000 klip audio** (**12.000 Bahasa Indonesia** + **12.000 Bahasa Inggris FSC**), total durasi **18,882 jam** (rata-rata 2,832 detik/klip).
* **Pembagian Partisi (70% / 15% / 15%)**:
  * **Train**: 16.800 klip (8.400 ID + 8.400 EN).
  * **Validation**: 3.600 klip (1.800 ID + 1.800 EN).
  * **Test**: 3.600 klip (1.800 ID + 1.800 EN).
* **8 Dimensi Audit Zero Data Leakage (ALL PASS)**:
  1. **Bahasa Indonesia (*Strict Unseen Utterance*)**: 4.358 frasa unik dibagi tanpa irisan (Train 3.065 frasa, Valid 647 frasa, Test 646 frasa $\rightarrow$ **0 kalimat yang sama antara Train dan Test**).
  2. **Bahasa Inggris (*Strict Speaker Disjoint*)**: 79 penutur dibagi terpisah (Train 53, Valid 13, Test 13 $\rightarrow$ **0 penutur bocor ke Test**).
  3. **Keunikan Binary SHA-256**: 0 duplikat audio dari 24.000 file.
  4. **Keseimbangan Kelas**: Seluruh 31 intent terwakili seimbang (*Normalized Shannon Entropy* Train = `0,9998`).
* **Inovasi Tahap 14 — Acoustic Anchor Injection**:
  * Haikal merekam **124 klip suara manusia biologis** nyata (`data/own_recordings/metadata.csv`): 31 intent $\times$ gaya tutur **Baku** (31), **Nyantai** (31), **Slang/Gaul** (31), plus 31 single-take baseline.
  * Diinjeksikan dengan teknik *oversampling 5x* (= 620 anchor) ke dalam 2.170 data latih sintetis (total 2.790 audio latih) dan **divalidasi murni melawan 124 rekaman suara asli Haikal**.

---

## 5. Hasil Eksperimen Terverifikasi (Studi Ablasi, Bilingual, & Hardening)

### 5.1 Bukti Mengapa Pretrained Transformer Wajib (Ablation Study Split B1 Unseen Utterance)
Dari `reports/metrics/summary.json` & `reports/tables/table_ablation.md`:
| Model / Eksperimen | Split Uji (Jumlah Sampel) | Exact Match (%) | Action (%) | Object (%) | Location (%) | Makna Ilmiah |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CRNN Klasik (From Scratch)** | B1 Unseen Utterance (5.670) | **0,83%** | 15,36% | 16,42% | 40,39% | Gagal total saat kalimat baru tidak ada di training (menghafal) |
| **Wav2Vec2 (Frozen Encoder)** | A Original Split (3.793) | **95,33%** | 98,76% | 96,70% | 99,76% | Fitur self-supervised kuat meski encoder dibekukan |
| **Wav2Vec2 (Fine-Tuned)** | B1 Unseen Utterance (5.670) | **95,87%** | 98,84% | 96,84% | 99,61% | Generalisasi tinggi pada kalimat yang belum pernah didengar |
| **Wav2Vec2 (Fine-Tuned)** | A Original Split (3.793) | **99,60%** | 99,76% | 99,89% | 99,89% | Melampaui baseline literatur FSC standar |

### 5.2 Evaluasi Model Bilingual 24K (`reports/multidomain_test_results.json`)
Model produksi `production_bilingual_w2v2` dievaluasi pada 3.600 sampel uji gabungan yang benar-benar terisolasi:
* **Unseen Indonesian Test (1.800 sampel)**: Exact Match **99,50%** (Action 99,50%, Object 100,00%, Location 100,00%, Macro F1 99,50%).
* **FSC English Test (1.800 sampel)**: Exact Match **98,83%** (Action 99,17%, Object 99,78%, Location 99,67%, Macro F1 98,85%).
* **Combined Bilingual Test (3.600 sampel)**: Exact Match **99,14%** (Macro F1 99,14%).

### 5.3 Hasil Phase 14 Retraining + Acoustic Anchor (`notebooks/04_hardened_acoustic_anchor_training.ipynb`)
Dilatih 10 Epochs di **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.4)** memakai PyTorch AMP FP16:
* **Epoch 1**: Train Loss `4,7569` | Val Loss `0,8038` | Exact Match **100,00%**
* **Epoch 2–3 (kalibrasi head)**: Exact Match `96,77%` $\rightarrow$ `99,19%`
* **Epoch 4–10 (stabil optimal)**: Train Loss turun mulus ke **`4,2130`** | Val Loss turun ke **`0,7546`** | Exact Match terkunci **`100,00%`** pada suara asli Haikal (Act 100%, Obj 100%, Loc 100%).

### 5.4 Kompresi Produksi: ONNX FP32 vs Dynamic INT8 Quantization (Notebook 04 Sel 8)
* **PyTorch Checkpoint (`svara_hardened.pt`)**: `360,25 MB`
* **ONNX FP32 (`svara_hardened.onnx`)**: `360,34 MB`
* **ONNX Dynamic INT8 (`svara_hardened_int8.onnx`)**: **`90,87 MB`** (**Kompresi 3,97x lebih kecil!**)
* **Verifikasi Paritas Numerik (PyTorch vs ONNX CPU)**: Selisih absolut maksimal = **`0,000001`** ($\le 10^{-4}$ $\rightarrow$ **PASSED**, nol penurunan akurasi).
* **Live Inference Tester pada Suara Slang/Nyantai Haikal (Notebook 04 Sel 9)**:
  * *"Idupin lampu kamar tidur ya"* (slang) $\rightarrow$ `(activate lights bedroom)` ✅ MATCH | Conf **96,0%** | Latensi **2.098,9 ms**
  * *"Stop musiknya sekarang ya"* (slang) $\rightarrow$ `(deactivate music none)` ✅ MATCH | Conf **95,9%** | Latensi **1.313,2 ms**
  * *"Kamar dingin naikin suhunya dong"* (nyantai) $\rightarrow$ `(increase heat bedroom)` ✅ MATCH | Conf **96,2%** | Latensi **1.751,7 ms**

### 5.5 Hasil Real-World 5-Domain Field Test (`reports/real_world_field_test_results.json`)
Diuji pada model terkuantisasi **`svara_hardened_int8.onnx`** dengan **50 perintah uji nyata** lintas 5 domain dan variasi gaya bicara (*colloquial, rising_pitch, calm, fast*):
* **Akurasi Exact Match Keseluruhan**: **46 / 50 = 92,00%**
* **Acceptance Rate**: **100,00%** (threshold penolakan/abstain diset pada `0,65` menggunakan metode *geometric mean* dengan *temperature scaling* `1,2`).
* **Rincian Per Domain (masing-masing 10 sampel)**:
  * **Media**: **100,0%** (10/10)
  * **Appliances**: **100,0%** (10/10)
  * **System**: **100,0%** (10/10)
  * **Climate**: **90,0%** (9/10)
  * **Lighting**: **70,0%** (7/10)
* **Analisis Jujur 4 Kasus Salah**:
  1. Seluruh prediksi `Action` tepat **50/50 (100%)**!
  2. 2 kasus salah memprediksi objek `lights` menjadi `music` pada frasa umum (*"Matikan semua lampu"*, *"Padamin seluruh lampu rumah"*).
  3. 1 kasus salah membedakan batas halus antara `lamp` (lampu meja) dan `lights` (*"Lampu meja tolong dimatikan"*).
  4. 1 kasus salah pada lokasi universal *"seluruh ruangan"* (*"Naikkan suhu seluruh ruangan"*) terprediksi `washroom` alih-alih `none`.
* **Kecepatan Inferensi Field Test**: Mean Latency **3.070,71 ms** (~3,07 detik), P95 Latency **4.838,53 ms**, Real-Time Factor (RTF) **1,2283**.

---

## 6. Implementasi Full-Stack & 3D Smart Home Digital Twin
* **Backend (`src/svara/serve/app.py`)**: FastAPI + Uvicorn, otomatis memuat `models/svara_hardened_int8.onnx`, menjalankan mesin status ruangan virtual (`device_state.py`), dan mengekspos REST API `/api/health`, `/api/predict`, `/api/devices`, `/api/devices/reset`.
* **Frontend (`web/`)**: React + Vite + TypeScript + Three.js dengan **3 Mode Interaktif**:
  1. **2D Floor Plan View**: Denah interaktif status perangkat tiap ruangan.
  2. **3D Home Overview**: Visualisasi rumah pintar 3 dimensi.
  3. **FPP 3D Walkthrough (Game Mode)**: Kontrol sudut pandang orang pertama (WASD + Mouse 360° PointerLock), Radar MiniMap, dan tombol **Spacebar Push-to-Talk** untuk mengendalikan lampu, lampu tidur, AC/suhu, dan musik secara *real-time*.
