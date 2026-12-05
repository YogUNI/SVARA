# SVARA — Dokumen Sumber Presentasi & NotebookLM (Terverifikasi 100% dari Log Eksperimen)

> **Prinsip Kejujuran Ilmiah (Zero Fabrication)**: Seluruh angka, metrik, arsitektur, dan hasil evaluasi pada dokumen ini diambil langsung dari artefak log resmi di repositori `YogUNI/SVARA` (`reports/`, `models/`, `src/`, `notebooks/04_hardened_acoustic_anchor_training.ipynb`). Perbedaan antara *kalibrasi anchor*, *uji terisolasi unseen*, dan *uji lapangan nyata* dijelaskan secara jujur dan transparan.

---

## 1. Identitas & Pembagian Peran Tim
* **Nama Proyek**: **SVARA** (*Smart Voice Assistant for Residential Automation*)
* **Mata Kuliah / Institusi**: Deep Learning — Program Studi Teknik Informatika, Universitas Mercu Buana
* **Tim Pengembang**:
  * **Yoga Gusti Rachmadi**: Lead ML Engineer (Arsitektur Wav2VecSLU, Pipeline Data & Audit, Training Bilingual 24K & Retraining RTX 4060, Kuantisasi ONNX INT8, Backend FastAPI, Frontend React + Three.js 3D Walkthrough).
  * **Haikal**: Acoustic Data Engineer & QA (124 rekaman suara biologis manusia gaya baku/nyantai/slang, QA Web 3D & Uji Lapangan, Laporan Bab 1–3, & Video Demo).
* **Repositori Resmi**: `https://github.com/YogUNI/SVARA` (branch `main`)
* **Paper Rujukan Utama**: Lugosch et al. (2019), *"Speech Model Pre-training for End-to-End Spoken Language Understanding"* (Interspeech), dan Baevski et al. (2020), *wav2vec 2.0* (NeurIPS).

---

## 2. Cerita Perjalanan & Evolusi Proyek (Dari Dataset Inggris -> Neural TTS -> Suara Asli Haikal)

Bagian ini merangkum **alur kronologis nyata** bagaimana SVARA dibangun dari nol hingga matang:

1. **Babak 1 — Mulai dari Dataset Penugasan Dosen (*Fluent Speech Commands* Inggris) & Temuan Jebakan**:
   * Dosen menugaskan sistem kendali rumah pintar memakai **FSC** (`30.043` klip bahasa Inggris, 97 penutur, 248 frasa, 31 *intent*) + `wav2vec 2.0`.
   * Audit `reports/data_audit.json` mengungkap **100% kalimat uji di Split A muncul di data latih** (`248/248` frasa sama).
   * Saat diuji jujur pada kalimat baru yang belum pernah dilihat (**Split B1 Unseen-Utterance**, 5.670 klip), akurasi Wav2Vec2 tercatat **95,87%** (vs Split A `99,60%` dan bobot awal 0-epoch `0,83%`).
   * **Kendala Nyata**: FSC hanya berbahasa Inggris formal, belum bisa dipakai penutur rumah tangga di Indonesia.

2. **Babak 2 — Pencarian Dataset Indonesia Gagal $\rightarrow$ Solusi Awal *Text-to-Speech* (`Microsoft Edge Neural TTS`)**:
   * Tim mencari dataset perintah suara rumah pintar berbahasa Indonesia yang terpetakan ke 31 *intent* FSC dan **tidak menemukan dataset publik yang cocok** (terlebih ragam santai/gaul seperti *"idupin lampu"*, *"matiin dong"*).
   * **Terobosan Awal**: Membuat korpus teks perintah Indonesia sendiri (`indonesian_smart_home_corpus_31_intents.csv`) lalu **men-generate audio menggunakan Neural TTS** (`scripts/synthesize_indonesian_dataset.py` dengan suara `id-ID-ArdiNeural` pria dan `id-ID-GadisNeural` wanita) menjadi `data/synthetic_indonesian`.
   * Hasil latih model bilingual generasi pertama (`bilingual_indonesian_w2v2`) pada 155 klip uji Indonesia baru mencapai **81,94%** Exact Match.

3. **Babak 3 — Ekspansi Korpus 4.495 Frasa, Augmentasi Akustik 26.970 Klip, & Korpus Bilingual 24K**:
   * Ekspansi NLP menghasilkan **4.495 frasa unik Indonesia** (145 frasa per *intent*), disintesis menjadi **8.990 klip TTS bersih**, lalu diberi simulasi akustik rumah & mikrofon laptop (*Schroeder Reverb* kamar tidur/ruang tamu, filter mic, derau kipas/AC `SNR 16–26 dB`, *speed perturbation*) menjadi **26.970 klip audio** (25,039 jam).
   * Model menengah (`robust_bilingual_w2v2`) naik ke **92,26%** (Indonesia) & **99,60%** (Inggris FSC).
   * Kemudian dibentuk **Balanced Bilingual 24K** (**12.000 ID + 12.000 EN**) dengan 8 dimensi audit *Zero Data Leakage* $\rightarrow$ model **`production_bilingual_w2v2`** mencetak **99,50%** (Unseen ID), **98,83%** (FSC EN), dan **99,14%** (Combined 3.600 klip uji).

4. **Babak 4 — Benturan Dunia Nyata: *"The Synthetic Prosody Trap"* (Kenapa Akhirnya Beralih Pakai Suara Asli Haikal!)**:
   * Saat dites live memakai mikrofon laptop di web 3D, tim menemukan kenyataan pahit (`docs/14_ROADMAP_PEMATANGAN_DEEP_LEARNING_REAL_WORLD.md`): model terlalu manja pada suara TTS Ardi (`115–125 Hz`) dan Gadis (`210–230 Hz`) yang datar/robotik! Begitu manusia asli bicara santai, cepat, atau bernada tanya, akurasi goyah. Ditambah lagi, frontend memotong audio di **3,5 detik** sehingga kata lokasi di ujung kalimat (*"...di dapur"*) terpotong!
   * Uji lapangan 50 kueri nyata sebelum pematangan penuh (commit `c5b5c3b`, 6 Nov 2026) baru mencapai **78,00%** (39/50 tepat, `Appliances 60%`).
   * **Perbaikan Total (Phase 11–14)**:
     * **Phase 11**: Memperpanjang batas audio frontend `3,5s -> 5,0s`, VAD stop `-48 dBFS` + padding anti-clipping `250 ms`.
     * **Phase 12**: *GPU Pitch Shift* seluruh **8.990 klip TTS** di RTX 4060 ke 10 profil vokal (`101–262 Hz`, 8,311 jam, *0% clipping*).
     * **Phase 13 & 14 (Acoustic Anchor Suara Asli Haikal)**: Haikal merekam **124 klip suara manusia asli** (gaya **Baku, Nyantai, Slang**, & baseline). Rekaman asli ini disuntikkan **5x oversampling** (620 anchor) + 2.170 data sintetis (= 2.790 audio latih) untuk *retraining* 10 epoch (RTX 4060 AMP FP16) di Notebook 04.
     * **Hasil Akhir di Lapangan Nyata**: Uji ulang 50 kueri yang sama melonjak dari **78,00% $\rightarrow$ 92,00% (46/50 tepat)**!

---

## 3. Latar Belakang Teknis: Mengapa Benchmark Lama & Cascaded ASR+NLU Kurang Ideal
1. **Kelemahan Arsitektur Tradisional (*Cascaded ASR $\rightarrow$ NLU*)**:
   * Tahap 1 mengubah suara ke teks (ASR), Tahap 2 membaca maksud dari teks (NLU).
   * **Efek Domino Galat (*Error Propagation*)**: Jika ASR salah dengar 1 kata akibat suara kipas/TV atau aksen lokal, NLU ikut salah fatal.
   * Menjalankan 2 model besar terpisah menghasilkan latensi tinggi dan umumnya bergantung pada server awan (*cloud*).
2. **Inti Pelajaran dari Audit FSC**:
   * **100% kalimat uji pada Split A ternyata muncul di data latih** (`248/248` frasa), sehingga split standar tidak cukup membuktikan kecerdasan model menghadapi kalimat baru (*unseen utterances*).

---

## 4. Arsitektur SVARA (*End-to-End Wav2Vec 2.0 + 3-Head Classifier*)
SVARA memetakan sinyal wicara mentah 16 kHz **langsung** menjadi tiga slot semantik tanpa teks perantara:
$$\text{Audio 16 kHz Mono} \rightarrow \text{Preprocessing Parity} \rightarrow \text{Wav2Vec 2.0 Encoder} \rightarrow \text{Masked Mean Pooling} \rightarrow 3\text{ Slot Heads}$$

* **Backbone (`src/svara/models/wav2vec_slu.py`)**: `facebook/wav2vec2-base` (**94.414.007 parameter** / ~94,41 juta): 7 lapisan CNN feature encoder dibekukan (`freeze_feature_encoder=True`), 12 Transformer layers (768 hidden dim, 12 attention heads), `Dropout(0.1)`.
* **3 Kepala Klasifikasi Linear Terpisah**:
  1. **Action Head** (6 kelas): `activate`, `deactivate`, `increase`, `decrease`, `bring`, `change language`.
  2. **Object Head** (14 kelas): `lights`, `lamp`, `heat`, `music`, `volume`, `juice`, `shoes`, `socks`, `newspaper`, `Chinese`, `English`, `German`, `Korean`, `none`.
  3. **Location Head** (4 kelas): `bedroom`, `kitchen`, `washroom`, `none`.
* **Total Ruang Intent Valid**: **31 intent kanonikal** lintas 5 domain (*Lighting, Climate, Media & Audio, Appliances/Robot Butler, System Language*).
* **Signal Hygiene & Parity (`src/svara/data/audio.py`, `reports/phase11_signal_hygiene_parity_audit.json`)**:
  * **Single Source of Truth**: Training dan backend serving memakai fungsi yang sama persis (perbedaan format array vs PCM16 hanya `0,000274`).
  * Laju `16.000 Hz` mono, maksimal `5,0 detik` (80.000 sampel).
  * Filter **Butterworth Bandpass 80–7.500 Hz** (buang dengung listrik/AC) + **Adaptive RMS -20,0 dBFS**.
  * **Dual-Threshold VAD** (`-32 dBFS` mulai, `-48 dBFS` berhenti) dengan **post-speech buffer 250 ms (4.000 sampel)** agar akhir kata pelan tidak terpotong (*anti-clipping*).

---

## 5. Rekayasa Korpus 24K & Audit Nol Kebocoran (*Zero Data Leakage*)
1. **Korpus Bahasa Indonesia (`reports/corpus_linguistic_audit.json`)**:
   * **4.495 frasa unik** (tepat 145 frasa per intent di semua 31 intent, 0 duplikat, 0 tabrakan label, Shannon entropy ratio `1,0000`).
2. **Korpus Balanced Bilingual 24K (`reports/bilingual_dataset_integration_summary.json`)**:
   * **24.000 klip audio** seimbang: **12.000 Bahasa Indonesia** (6.000 pria, 6.000 wanita) + **12.000 Bahasa Inggris FSC** (6.238 pria, 5.762 wanita), total **18,882 jam** (rata-rata 2,832 detik/klip).
   * Split **70% / 15% / 15%**: Train **16.800** (`8.400 ID + 8.400 EN`), Valid **3.600** (`1.800 ID + 1.800 EN`), Test **3.600** (`1.800 ID + 1.800 EN`).
3. **8 Dimensi Audit Zero Data Leakage (`reports/zero_data_leakage_audit.json`) — ALL PASS**:
   * **Unseen Utterance Indonesia**: 4.358 frasa unik dibagi tanpa irisan (`3.065` Train, `647` Valid, `646` Test $\rightarrow$ **0 kalimat uji muncul di Train**).
   * **Speaker-Disjoint Inggris**: 79 penutur dibagi terpisah (`53` Train, `13` Valid, `13` Test $\rightarrow$ **0 penutur bocor ke Test**).
   * **Binary Hash SHA-256**: 0 file audio duplikat dari 24.000 berkas.
4. **Rekaman Suara Manusia Nyata (`reports/own_recordings_audit.json`)**:
   * Haikal merekam **124 klip suara manusia biologis** (31 intent $\times$ gaya **Baku**, **Nyantai**, **Slang**, plus 31 baseline single-take), terverifikasi 100% tanpa peringatan.

---

## 6. Seluruh Hasil Training & Pengujian Nyata (Lengkap & Jujur)

### 6.1 Perbandingan Benchmark FSC Standar vs Strict Unseen-Utterance (`reports/metrics/summary.json`, `table_ablation.md`)
| Run ID | Skenario Eksperimen | Sampel Uji | Exact Match (%) |
| :--- | :--- | :---: | :---: |
| `20261010-0836_wav2vec2_B1_s42` | Evaluasi bobot awal acak (0 epoch) pada **Split B1 Unseen** | 5.670 | **0,83%** |
| `20261009-1851_wav2vec2_A_s42` | Fine-tuning 1 epoch pada **Split A Standar** | 3.793 | **95,33%** |
| `20261010-0128_wav2vec2_B1_s42` | Fine-tuning 6 epoch (Best Ep.3) pada **Split B1 Unseen** | 5.670 | **95,87%** |
| `20261009-1953_wav2vec2_A_s42` | Fine-tuning 9 epoch (Best Ep.6) pada **Split A Standar** | 3.793 | **99,60%** |

*Makna Ilmiah*: Saat diuji jujur pada kalimat baru yang belum pernah dilihat di training (Split B1, 5.670 klip), akurasi Wav2Vec2 tercatat **95,87%** (turun 3,73% dibanding Split A `99,60%` karena hilangnya efek hafalan frasa).

### 6.2 Evolusi Progres Model Indonesia Hingga Bilingual 24K
* **Model Awal Indonesia (`bilingual_indonesian_w2v2`, 155 sampel ID)**: Exact Match **81,94%**.
* **Model Menengah (`robust_bilingual_w2v2`)**: Exact Match **92,26%** (155 sampel ID) & **99,60%** (3.793 sampel EN).
* **Model Produksi Bilingual 24K (`production_bilingual_w2v2`)**:
  * Dilatih 10 epoch (`train_log.csv`), checkpoint terbaik di Epoch 7 (`Val Exact Match = 98,69%` pada 3.600 data validasi terisolasi, `train_loss 4,9223 -> 0,9618`, `val_loss 2,5168 -> 1,0089`).
  * Hasil pada **3.600 Unseen Test Set (`reports/multidomain_test_results.json`)**:
    * **Unseen Indonesian Test (1.800 klip)**: **99,50%** Exact Match (Action 99,50%, Object 100%, Location 100%, Macro F1 99,50%).
    * **FSC English Test (1.800 klip)**: **98,83%** Exact Match (Macro F1 98,85%).
    * **Combined Bilingual Test (3.600 klip)**: **99,14%** Exact Match (Macro F1 99,14%).

### 6.3 Phase 14 Hardened Acoustic Anchor Retraining (`notebooks/04_hardened_acoustic_anchor_training.ipynb`)
* **Tujuan**: Mengkalibrasi model agar mengenali prosodi alami, intonasi santai, dan *slang* suara manusia nyata.
* **Setup Hardware & Data**: GPU **NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM, CUDA 12.4)**, PyTorch AMP FP16, 10 Epochs, warm-start `best_slu_model.pt`. Data latih = **2.790 klip** (`2.170` sintetis + **620 klip *oversampling 5x*** dari 124 rekaman Haikal). Validasi pada **124 klip Haikal**.
* **Hasil Konvergensi**: Train Loss turun `4,7569` $\rightarrow$ **`4,2130`**, Val Loss turun `0,8038` $\rightarrow$ **`0,7546`**. Akurasi validasi bergerak `100,00%` (Ep.1) $\rightarrow$ `96,77%` (Ep.2) $\rightarrow$ `99,19%` (Ep.3) $\rightarrow$ stabil **`100,00%`** pada Ep.4–10.
* **Transparansi Akademis (PENTING!)**: Angka `100,00%` ini menunjukkan **penyerapan/kalibrasi domain akustik pada 124 anchor Haikal** (karena klip tersebut ikut diinjeksi 5x di data latih). Uji kebolehan sesungguhnya di dunia nyata dibuktikan pada **Field Test 50 kueri terpisah** di bawah ini!

### 6.4 Kompresi Produksi ONNX Dynamic INT8 & Live Inference Tester
* **Ukuran File**: PyTorch `.pt` `360,25 MB` $\rightarrow$ ONNX FP32 `360,34 MB` $\rightarrow$ **ONNX Dynamic INT8 `90,87 MB` (Kompresi 3,97x)**.
* **Paritas Numerik (PyTorch vs ONNX CPU)**: Selisih absolut maksimal = **`0,000001`** ($\le 10^{-4}$ $\rightarrow$ **PASSED**, tanpa penurunan presisi).
* **Kebijakan Penolakan (`svara_hardened_int8.meta.json`)**: `geometric_mean`, temperature `1,2`, **threshold reject = `0,65`**.
* **Live Inference Tester (Cell 18, 3 Klip Slang/Nyantai Haikal)**:
  * *"Idupin lampu kamar tidur ya"* (slang) $\rightarrow$ `activate lights bedroom` ✅ | Conf **96,0%** | **2.098,9 ms**
  * *"Stop musiknya sekarang ya"* (slang) $\rightarrow$ `deactivate music none` ✅ | Conf **95,9%** | **1.313,2 ms**
  * *"Kamar dingin naikin suhunya dong"* (nyantai) $\rightarrow$ `increase heat bedroom` ✅ | Conf **96,2%** | **1.751,7 ms**

### 6.5 Hasil Real-World 5-Domain Field Test: Sebelum (`78%`) vs Sesudah Hardening (`92%`)
* **Sebelum Retraining Penuh (6 Nov 2026, commit `c5b5c3b`)**: 50 kueri nyata baru mencapai **39 / 50 = 78,00%** Exact Match (`Acceptance Rate 96,00%`, domain `Appliances` masih `60%`).
* **Sesudah Retraining Hardened Final RTX 4060 (7 Nov 2026, `reports/real_world_field_test_results.json`)** memakai `models/svara_hardened_int8.onnx`:
  * **Exact Match Keseluruhan**: Melonjak **+14,00%** menjadi **46 / 50 = 92,00%** (Slot `Action` tepat **50/50 = 100%**!).
  * **Acceptance Rate (`threshold = 0,65`)**: **100,00%**.
  * **Kecepatan CPU**: Mean Latency **3.070,71 ms** (~3,07 s), P95 Latency **4.838,53 ms**, RTF **1,2283**.
  * **Breakdown Domain**: Media **10/10 (100%)**, Appliances **10/10 (100%)**, System **10/10 (100%)**, Climate **9/10 (90%)**, Lighting **7/10 (70%)**.
  * **Breakdown Gaya Tutur**: `colloquial` **14/14 (100%)**, `rising_pitch` **8/8 (100%)**, `fast` **5/5 (100%)**, `calm` **19/22 (86,36%)**, `formal` **0/1 (0%)**.
  * **4 Kasus Gagal Nyata (Error Analysis Jujur)**:
    1. ID 3 (`Lighting`, `calm`): *"Matikan semua lampu"* $\rightarrow$ salah objek (`music`, seharusnya `lights`).
    2. ID 9 (`Lighting`, `formal`): *"Padamin seluruh lampu rumah"* $\rightarrow$ salah objek (`music`, seharusnya `lights`).
    3. ID 10 (`Lighting`, `calm`): *"Lampu meja tolong dimatikan"* $\rightarrow$ salah objek (`lights`, seharusnya `lamp`).
    4. ID 18 (`Climate`, `calm`): *"Naikkan suhu seluruh ruangan"* $\rightarrow$ salah lokasi (`washroom`, seharusnya `none`).

---

## 7. Implementasi Aplikasi Web & 3D Smart Home Simulator
* **Backend (`src/svara/serve/app.py`)**: FastAPI + Uvicorn otomatis memuat `models/svara_hardened_int8.onnx` dan mengelola mesin status perangkat hunian (`/api/predict`, `/api/devices`, `/api/health`).
* **Frontend (`web/src/App.tsx`)**: React + TypeScript + Three.js dengan **3 Tampilan Interaktif**:
  1. **2D Floor Plan**: Denah kontrol per ruangan (*kitchen, bedroom, washroom, hall*).
  2. **3D Home View**: Model 3D rumah pintar menyeluruh.
  3. **FPP 3D Walkthrough (Game Mode)**: Jelajah sudut pandang orang pertama (WASD + Mouse 360° + Radar MiniMap) dan kendali suara langsung menggunakan tombol **Spacebar (*Push-to-Talk*)**.

---

## 8. Aset Grafik Asli yang Tersedia untuk Slide Visual (`reports/figures/`)
1. `eda_split_overlap_comparison.png` — Bukti visual kebocoran kalimat di FSC Split A vs nol kebocoran di split SVARA.
2. `eda_audio_spectrogram_examples.png` — Contoh spektrogram gelombang audio perintah suara.
3. `eda_intents_distribution.png` & `eda_slots_distribution.png` — Keseimbangan 31 intent dan distribusi slot.
4. `eda_clips_per_speaker.png` & `eda_demographic_distribution.png` — Sebaran penutur dan demografi.
5. `eda_duration_histogram.png` — Sebaran durasi audio (dasar pemilihan batas 5 detik).
6. `training_convergence_curves.png` — Kurva konvergensi loss dan akurasi training/validation.
