# DOKUMEN MASTER LAPORAN TUGAS BESAR — BAGIAN 2 (BAB 5 s.d. BAB 8, DAFTAR PUSTAKA, DAN LAMPIRAN)

> **Catatan Integritas Data**: Seluruh angka pelatihan, evolusi akurasi, kompresi ONNX INT8, dan hasil uji lapangan 50 kueri pada dokumen ini bersumber 100% dari log resmi di `reports/` dan `notebooks/04_hardened_acoustic_anchor_training.ipynb` tanpa angka rekaan.

---

# BAB 5. IMPLEMENTASI

## 5.1 Lingkungan Implementasi

Pengembangan, pelatihan, kuantisasi, dan pengujian sistem SVARA dilaksanakan pada lingkungan perangkat keras dan perangkat lunak yang tercatat langsung di `reports/runs/production_bilingual_w2v2/env.txt` dan keluaran Cell 1 `notebooks/04_hardened_acoustic_anchor_training.ipynb`:

1. **Lingkungan Perangkat Keras (*Hardware Environment*)**:
   * **GPU Utama Pelatihan**: **NVIDIA GeForce RTX 4060 Laptop GPU** (`8.188 MiB` / ~8,00 GB VRAM) dengan dukungan akselerasi Tensor Core FP16 (CUDA Version `12.4`).
   * **Mesin Pelatihan & Server Uji Lokal**: Laptop Axioo Pongo dengan prosesor **`12th Gen Intel(R) Core(TM) i7-12650H`**, RAM **`16 GB`** (`15,73 GB` terbaca sistem), dan sistem operasi Windows (`CPUExecutionProvider` untuk pengujian ONNX Runtime).
   * **Lingkungan Pelatihan Sekunder (Awan)**: Google Colab GPU melalui skrip `notebooks/colab_runner.ipynb` untuk sinkronisasi repositori dan eksperimen awal.

2. **Lingkungan Perangkat Lunak & Versi Pustaka (*Software Environment*)**:
   * **Interpreter & Kerangka Deep Learning**: Python `3.13.5`, PyTorch `2.6.0+cu124`, Torchaudio `2.6.0+cu124`.
   * **Pustaka Transformer & Audio**: HuggingFace Transformers `5.19.0` (backbone `facebook/wav2vec2-base`), SoundFile, SciPy, NumPy, Pandas, Scikit-Learn, Matplotlib.
   * **Mesin Kuantisasi & Inferensi**: ONNX, ONNX Runtime `1.30.0` (`quantize_dynamic` `QInt8`).
   * **Backend & Antarmuka Web**: FastAPI, Uvicorn, Pydantic, React, Vite, TypeScript, Three.js, Tailwind CSS, serta `pytest` (27 berkas pengujian).

## 5.2 Implementasi Program

Struktur proyek SVARA diorganisasikan secara modular agar kode pemodelan di `src/svara/` terpisah rapi dari skrip CLI, notebook analisis, dan aplikasi web demo:

```text
SVARA/
├── configs/                        # Konfigurasi YAML & peta intent
│   ├── intent_map.json             # Daftar 31 intent kanonikal & vocab 3 slot
│   ├── model_w2v2_base.yaml        # Konfigurasi backbone wav2vec2 & hyperparameter
│   └── splits.yaml                 # Definisi pemisahan dataset anti-leakage
├── data/                           # Korpus & rekaman (data mentah di-gitignore)
│   ├── bilingual_massive/splits/   # train.csv (16.800), valid.csv (3.600), test.csv (3.600)
│   ├── own_recordings/             # 124 rekaman vokal asli Haikal + metadata.csv
│   └── raw/                        # Fluent Speech Commands (30.043 klip)
├── models/                         # Artefak model final & metadata deployment
│   ├── svara_hardened.pt           # Checkpoint PyTorch pasca-hardening (360,25 MB)
│   ├── svara_hardened.onnx         # Model ONNX FP32 (360,34 MB)
│   ├── svara_hardened_int8.onnx    # Model ONNX Dynamic INT8 (90,87 MB)
│   └── svara_hardened_int8.meta.json # Metadata slot, temperature=1.2, threshold=0.65
├── notebooks/                      # Notebook eksekusi eksperimen
│   ├── 01_data_audit_and_eda.ipynb
│   ├── 02_bilingual_corpus_expansion.ipynb
│   ├── 03_wav2vec2_training_pipeline.ipynb
│   └── 04_hardened_acoustic_anchor_training.ipynb # Notebook final RTX 4060
├── reports/                        # Bukti eksperimen, grafik, & tabel resmi
│   ├── metrics/summary.json        # Ringkasan 4 eksperimen baseline Split A & B1
│   ├── runs/production_bilingual_w2v2/ # Log & metrik bilingual 24K
│   ├── figures/                    # 8 grafik EDA & kurva konvergensi (.png)
│   ├── real_world_field_test_results.json # Hasil uji lapangan 50 kueri live
│   └── zero_data_leakage_audit.json # Hasil audit 8 dimensi anti-kebocoran
├── scripts/                        # Skrip otomasi CLI
│   ├── export_hardened_onnx.py     # Ekspor ONNX FP32 + quantize INT8 + parity test
│   └── train_hardened_bilingual_w2v2.py # Dataset & utilitas training hardened
├── src/svara/                      # Paket Python inti SVARA
│   ├── data/audio.py               # Single-source preprocessing train/serve
│   ├── models/wav2vec_slu.py       # Kelas PyTorch Wav2VecSLU Multi-Head
│   └── serve/                      # app.py (FastAPI), inference.py, device_state.py
├── web/                            # Aplikasi React + Three.js 3D Walkthrough
└── tests/                          # 27 berkas pengujian otomatis pytest
```

## 5.3 Kode Penting (Script Implementasi Inti)

### 5.3.1 Pemrosesan Sinyal Deterministik (`src/svara/data/audio.py`)
Seluruh pelatihan dan inferensi web wajib memanggil fungsi pemrosesan sinyal yang sama agar distribusi fitur audio tidak pernah bergeser antara fase training dan deployment:

```python
BANDPASS_LOW_CUT = 80.0
BANDPASS_HIGH_CUT = 7500.0
DEFAULT_TARGET_RMS_DBFS = -20.0
DEFAULT_VAD_START_DBFS = -32.0
DEFAULT_VAD_STOP_DBFS = -48.0
DEFAULT_VAD_PAD_MS = 250.0

def apply_butterworth_bandpass(waveform, sr=16000, lowcut=80.0, highcut=7500.0, order=2):
    """Filter zero-phase Butterworth orde-2 untuk mengisolasi pita vokal manusia."""
    if len(waveform) <= 3 * (2 * order + 1):
        return waveform
    nyq = 0.5 * sr
    b, a = signal.butter(order, [max(0.001, lowcut / nyq), min(0.999, highcut / nyq)], btype="bandpass")
    return signal.filtfilt(b, a, waveform).astype(np.float32)

def adaptive_rms_normalize(waveform, target_dbfs=-20.0, max_gain_db=30.0, min_rms_threshold=1e-4, eps=1e-7):
    """Menyetarakan energi audio ke -20 dBFS dengan batas penguatan & anti-clipping."""
    waveform = np.asarray(waveform, dtype=np.float32)
    current_rms = float(np.sqrt(np.mean(waveform ** 2)))
    if len(waveform) == 0 or current_rms < min_rms_threshold:
        return waveform
    clamped_gain = min((10.0 ** (target_dbfs / 20.0)) / (current_rms + eps), 10.0 ** (max_gain_db / 20.0))
    normalized = waveform * clamped_gain
    peak = float(np.max(np.abs(normalized)))
    return (normalized / peak if peak > 1.0 else normalized).astype(np.float32)
```

### 5.3.2 Arsitektur Model Deep Learning Multi-Head (`src/svara/models/wav2vec_slu.py`)
Kelas `Wav2VecSLU` memanfaatkan `Wav2Vec2Model` pra-latih, membekukan *CNN feature encoder*, menerapkan *length-aware mean pooling* dengan masker atensi, serta memecah vektor keluaran 768 dimensi ke tiga kepala klasifikasi linear terpisah:

```python
class Wav2VecSLU(nn.Module):
    """wav2vec 2.0 based Spoken Language Understanding model."""

    def __init__(
        self,
        pretrained_model_name_or_path: str = "facebook/wav2vec2-base",
        n_action: int = 6,
        n_object: int = 14,
        n_location: int = 4,
        n_joint: Optional[int] = 31,
        freeze_feature_encoder: bool = True,
        dropout: float = 0.1,
        apply_spec_augment: bool = True,
    ):
        super().__init__()
        config = AutoConfig.from_pretrained(pretrained_model_name_or_path, apply_spec_augment=apply_spec_augment)
        self.enc = Wav2Vec2Model.from_pretrained(pretrained_model_name_or_path, config=config)

        if freeze_feature_encoder:
            self.enc.freeze_feature_encoder()  # Bekukan 7 layer CNN awal

        d = self.enc.config.hidden_size  # 768 dimensi
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({
            "action": nn.Linear(d, n_action),
            "object": nn.Linear(d, n_object),
            "location": nn.Linear(d, n_location),
        })
        self.joint = nn.Linear(d, n_joint) if n_joint is not None else None
```

### 5.3.3 Pelatihan AMP FP16 & Ekspor Kuantisasi (`notebooks/04_hardened_acoustic_anchor_training.ipynb` & `scripts/export_hardened_onnx.py`)
Pelatihan tahap hardening dijalankan pada RTX 4060 dengan *differential learning rate* (`encoder = 3e-5`, `heads = 1e-3`), *cosine warmup* 10%, `label_smoothing = 0.05`, dan *PyTorch AMP FP16*, lalu diekspor menjadi ONNX FP32 beraxis waktu dinamis dan dikuantisasi ke `QInt8` menggunakan `onnxruntime.quantization.quantize_dynamic`, disertai verifikasi selisih numerik PyTorch vs ONNX Runtime CPU ($\le 10^{-4}$).

---

# BAB 6. HASIL DAN EVALUASI

## 6.1 Hasil Training

Evaluasi pelatihan pada proyek SVARA mencakup dua tahap pelatihan utama yang saling melengkapi: (1) pelatihan korpus utama **Balanced Bilingual 24K (`production_bilingual_w2v2`)** sebagai model dasar dwibahasa berisolasi penuh, dan (2) **Phase 14 Hardened Acoustic Anchor Retraining** untuk mengadaptasi suara manusia nyata ragam baku, santai, dan *slang*.

### 6.1.1 Konvergensi Pelatihan Utama Bilingual 24K (`reports/runs/production_bilingual_w2v2/train_log.csv`)
Model dilatih selama 10 *epoch* pada **16.800 klip latih** (8.400 ID + 8.400 EN) dan dievaluasi setiap *epoch* pada **3.600 klip validasi terisolasi** (tanpa irisan kalimat ID dan tanpa irisan penutur EN):

**Tabel 6.1** Log Konvergensi Pelatihan Model Utama `production_bilingual_w2v2` (10 Epochs)
| Epoch | Train Loss | Val Loss | Train Exact Match (%) | Val Exact Match (%) | Val Action (%) | Val Object (%) | Val Location (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4,9223 | 2,5168 | 21,24% | 61,28% | 75,33% | 82,42% | 95,83% |
| 2 | 1,6722 | 1,2762 | 81,98% | 93,22% | 95,06% | 97,86% | 99,28% |
| 3 | 1,1722 | 1,1469 | 94,89% | 96,19% | 97,14% | 98,69% | 99,67% |
| 4 | 1,0550 | 1,0420 | 97,62% | 97,97% | 98,67% | 99,28% | 99,78% |
| 5 | 1,0221 | 1,0631 | 98,27% | 97,89% | 98,58% | 99,08% | 99,75% |
| 6 | 0,9982 | 1,0278 | 98,85% | 98,28% | 99,06% | 99,31% | 99,61% |
| **7 (Best)** | **0,9815** | **1,0089** | **99,10%** | **98,69%** | **99,19%** | **99,39%** | **99,75%** |
| 8 | 0,9711 | 1,0235 | 99,20% | 98,50% | 98,97% | 99,44% | 99,86% |
| 9 | 0,9663 | 1,0290 | 99,27% | 98,36% | 98,75% | 99,44% | 99,83% |
| 10 | 0,9618 | 1,0228 | 99,37% | 98,36% | 98,78% | 99,44% | 99,81% |

Titik optimal (*best checkpoint*) dicapai pada **Epoch ke-7** dengan *Validation Loss* terendah **`1,0089`** dan akurasi *Validation Exact Match* sebesar **`98,69%`** pada 3.600 data validasi terisolasi.

### 6.1.2 Konvergensi Phase 14 Acoustic Anchor Retraining (`notebooks/04_hardened_acoustic_anchor_training.ipynb`)
Berangkat dari *warm-start* bobot `reports/models/best_slu_model.pt`, model dilatih ulang selama 10 *epoch* di GPU NVIDIA GeForce RTX 4060 (PyTorch AMP FP16) pada **2.790 audio latih** (2.170 klip sintetis + **620 klip *oversampling 5x* dari 124 rekaman vokal asli Haikal**) dan dipantau terhadap himpunan validasi **124 klip suara asli Haikal**:

**Tabel 6.2** Log Konvergensi Pelatihan Phase 14 Hardened Acoustic Anchor (10 Epochs)
| Epoch | Train Loss | Val Loss | Val Exact Match (%) | Action Acc (%) | Object Acc (%) | Location Acc (%) | Keterangan Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 4,7569 | 0,8038 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan (`svara_hardened.pt`) |
| 2 | 4,4997 | 0,8515 | 96,77% | 100,0% | 96,8% | 100,0% | Kalibrasi bobot head |
| 3 | 4,3855 | 0,8006 | 99,19% | 100,0% | 100,0% | 99,2% | Kalibrasi bobot head |
| 4 | 4,3524 | 0,7650 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| 5 | 4,2862 | 0,7580 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| 6 | 4,2664 | 0,7613 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| 7 | 4,2628 | 0,7558 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| 8 | 4,2495 | 0,7549 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| 9 | 4,2243 | 0,7546 | 100,00% | 100,0% | 100,0% | 100,0% | Disimpan |
| **10** | **4,2130** | **0,7546** | **100,00%** | **100,0%** | **100,0%** | **100,0%** | **Model Final Disimpan** |

> **Catatan Metodologis Penting (Anti-Overclaiming)**: Angka validasi **100,00%** pada Tabel 6.2 merupakan ukuran **penyerapan/kalibrasi domain akustik (*acoustic anchor absorption*)** karena 124 rekaman suara Haikal tersebut turut diinjeksi sebanyak 5x ke dalam batch data latih agar model mengenali karakter intonasi lokal santai/gaul. Angka tersebut **tidak diklaim sebagai akurasi generalisasi data baru (*unseen*)**. Kemampuan generalisasi murni pada data yang tidak pernah dilihat model dievaluasi secara ketat pada Sub-bab 6.3 (*Unseen Test* 3.600 sampel), Sub-bab 6.4 (Split B1 FSC), dan Sub-bab 7.3 (*Real-World Field Test* 50 sampel).

## 6.2 Confusion Matrix & Pemetaan Kesalahan Slot

Karena ruang keluaran SVARA tersusun atas tiga slot independen (`action` 6 kelas, `object` 14 kelas, `location` 4 kelas) yang membentuk 31 *intent* kanonikal, pemetaan kesalahan dilakukan melalui rincian akurasi per-slot serta pola tertukarnya prediksi (*confusion pairs*) pada log pengujian (`reports/multidomain_test_results.json` dan `reports/real_world_field_test_results.json`) — alih-alih sekadar menampilkan matriks 31×31 yang padat:
1. **Slot Action (6 Kelas)**: Mencapai **99,31%** pada Combined Test 3.600 sampel (**99,50%** ID, **99,17%** EN), serta mencapai **100,00% (50/50 tepat)** pada pengujian lapangan nyata 50 kueri. Penanda kata kerja perintah (*nyalain/matikan/naikkan/turunkan*) sangat distingtif di domain akustik.
2. **Slot Object (14 Kelas)**: Mencapai **99,89%** pada Combined Test (**100,00%** Unseen ID, **99,78%** FSC EN). Namun pada uji lapangan nyata, terdapat dua pola tertukarnya prediksi (*confusion pairs*) utama: `lights` $\rightarrow$ `music` pada frasa universal *"semua/seluruh lampu"* (`2` kasus), serta `lamp` $\rightarrow$ `lights` pada kueri *"lampu meja"* (`1` kasus).
3. **Slot Location (4 Kelas)**: Mencapai **99,83%** pada Combined Test (**100,00%** Unseen ID, **99,67%** FSC EN). Satu-satunya kekeliruan lokasi di uji lapangan muncul pada `none` $\rightarrow$ `washroom` saat memprediksi ujaran universal *"seluruh ruangan"* (`1` kasus).

## 6.3 Evaluasi Kinerja

Tabel 6.3 menyajikan rekapitulasi jujur seluruh evolusi pengujian model dari eksperimen awal bahasa Indonesia hingga model produksi dwibahasa 24K (bersumber dari `reports/runs/bilingual_indonesian_w2v2/test_metrics.json`, `reports/runs/robust_bilingual_w2v2/test_metrics.json`, dan `reports/multidomain_test_results.json`):

**Tabel 6.3** Evolusi Kinerja Evaluasi Model SVARA pada Berbagai Tahap Pengembangan
| Tahap / Model | Himpunan Data Uji (Unseen Test) | Sampel | Action Acc (%) | Object Acc (%) | Location Acc (%) | Exact Match (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tahap Awal (`bilingual_indonesian_w2v2`)** | Uji Mandiri Bahasa Indonesia | 155 | 92,90% | 92,26% | 96,13% | **81,94%** |
| **Tahap Menengah (`robust_bilingual_w2v2`)** | Uji Bahasa Indonesia (Robust) | 155 | 97,42% | 94,84% | 99,35% | **92,26%** |
| **Tahap Menengah (`robust_bilingual_w2v2`)** | FSC English Test (Split A) | 3.793 | 99,79% | 99,84% | 99,89% | **99,60%** |
| **Produksi Bilingual 24K (`production_bilingual_w2v2`)** | **Unseen Indonesian Test** | 1.800 | 99,50% | 100,00% | 100,00% | **99,50%** |
| **Produksi Bilingual 24K (`production_bilingual_w2v2`)** | **FSC English Test (Speaker-Disjoint)** | 1.800 | 99,17% | 99,78% | 99,67% | **98,83%** |
| **Produksi Bilingual 24K (`production_bilingual_w2v2`)** | **Combined Bilingual Test (Gabungan)** | **3.600** | **99,31%** | **99,89%** | **99,83%** | **99,14%** |

Kenaikan akurasi Indonesia dari **81,94%** $\rightarrow$ **92,26%** $\rightarrow$ **99,50%** membuktikan bahwa ekspansi korpus ke 12.000 klip Indonesia terisolasi disertai higienitas sinyal (-20 dBFS & bandpass filter) mampu menutup kesenjangan performa secara signifikan.

## 6.4 Ablation Study (Split A vs Split B1 & Kontrol Baseline)

Untuk membuktikan perbedaan antara split standar (di mana kalimat uji muncul di pelatihan) dan split jujur *unseen-utterance* (Split B1), hasil seluruh eksekusi tercatat pada `reports/metrics/summary.json` dan `reports/tables/table_ablation.md`:

**Tabel 6.4** Hasil Evaluasi Run Tercatat pada Benchmark FSC (Split A vs Split B1)
| Kode Run ID | Kondisi Pelatihan & Split Uji | Sampel | Exact Match (%) | Action (%) | Object (%) | Location (%) | 95% Confidence Interval |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `20261010-0836_wav2vec2_B1_s42` | Evaluasi bobot awal acak (0 epoch) pada **B1_test** | 5.670 | **0,83%** | 15,36% | 16,42% | 40,39% | [0,62%, 1,08%] |
| `20261009-1851_wav2vec2_A_s42` | Fine-tuning 1 epoch (Val 89,18%) pada **A_test** | 3.793 | **95,33%** | 98,76% | 96,70% | 99,76% | [94,65%, 95,97%] |
| `20261010-0128_wav2vec2_B1_s42` | Fine-tuning 6 epoch (Best Ep.3) pada **B1_test** | 5.670 | **95,87%** | 98,84% | 96,84% | 99,61% | [95,33%, 96,38%] |
| `20261009-1953_wav2vec2_A_s42` | Fine-tuning 9 epoch (Best Ep.6) pada **A_test** | 3.793 | **99,60%** | 99,76% | 99,89% | 99,89% | [99,39%, 99,79%] |

*Temuan Utama*:
1. Tanpa *fine-tuning* (0 epoch), arsitektur hanya menghasilkan akurasi acak **0,83%** di Split B1.
2. Pada Split A (kalimat uji pernah muncul di data latih), 1 epoch saja sudah mencapai **95,33%** dan 9 epoch mencapai **99,60%**.
3. Ketika diuji jauh lebih ketat pada **Split B1 (5.670 kalimat uji yang benar-benar baru)**, akurasi *Exact Match* tercatat **95,87%**. Selisih sekitar 3,73% antara Split A (`99,60%`) dan Split B1 (`95,87%`) membuktikan adanya kontribusi hafalan frasa di split standar FSC, sekaligus membuktikan bahwa `wav2vec 2.0` tetap mampu menggeneralisasi frasa baru dengan sangat kuat (>95%).

## 6.5 Analisis Hasil & Mekanisme Penolakan (*Reject Threshold*)
Berdasarkan metadata resmi `models/svara_hardened_int8.meta.json`, sistem menghitung skor keyakinan gabungan dari ketiga kepala slot menggunakan **geometric mean** dengan *temperature scaling* `T = 1,2`:
$$\text{Confidence}_{\text{overall}} = \left(\max P_T(\text{action}) \cdot \max P_T(\text{object}) \cdot \max P_T(\text{location})\right)^{1/3}$$
Sistem menetapkan ambang batas penolakan resmi pada **$\tau = 0,65$**. Apabila $\text{Confidence}_{\text{overall}} < 0,65$, prediksi ditolak (*abstain/rejected*) dan tidak ada perangkat rumah pintar yang diaktifkan. Catatan jujur dari pengujian lapangan: pada 50 kueri valid di Tabel 7.3 seluruhnya diterima (`100%` acceptance rate); evaluasi kuantitatif khusus suara di luar domain (*out-of-domain* / percakapan bebas) direkomendasikan sebagai lanjutan untuk mengukur *false-accept rate* secara terpisah.

---

# BAB 7. IMPLEMENTASI (DEPLOYMENT & PENGUJIAN)

## 7.1 Deployment Arsitektur Sistem

Sistem SVARA di-deploy secara lokal (*on-premise CPU inference*) dan siap diuji lintas perangkat melalui arsitektur dua lapis:
1. **Peladen Backend FastAPI (`src/svara/serve/app.py`)**:
   * Secara otomatis memprioritaskan pemuatan model `models/svara_hardened_int8.onnx` beserta `models/svara_hardened_int8.meta.json`.
   * Menyediakan endpoint REST API: `GET /api/health`, `GET /api/model-info`, `POST /api/predict` (menerima unggahan audio biner), serta `GET /api/devices` dan `POST /api/devices/reset` untuk mengelola status rumah virtual (`device_state.py`).
2. **Aplikasi Web & 3D Smart Home Walkthrough (`web/src/App.tsx`)**:
   * Dibangun menggunakan React, Vite, TypeScript, dan Three.js.
   * Menyediakan **3 tampilan interaktif**: **2D Floor Plan**, **3D Home Overview**, dan **FPP 3D Walkthrough (Game Mode)**.
   * Dalam mode FPP Walkthrough, pengguna menelusuri ruangan (*kitchen*, *bedroom*, *washroom*, *living hall*) memakai tombol **WASD** dan **Mouse 360°**, melihat radar mini-map, lalu menahan **Spacebar (*Push-to-Talk*)** untuk mengucapkan perintah suara yang seketika mengubah status lampu/AC/musik secara *real-time*.

## 7.2 Pengukuran Kinerja Model dan Efisiensi Kuantisasi

Pengukuran ukuran berkas dan paritas numerik ekspor model dari PyTorch ke ONNX FP32 dan Dynamic INT8 Quantization pada `notebooks/04_hardened_acoustic_anchor_training.ipynb` (Cell 16 & Cell 18) serta benchmark CPU lapangan (`reports/real_world_field_test_results.json`) dirangkum pada Tabel 7.1:

**Tabel 7.1** Hasil Terukur Ekspor, Kuantisasi Dynamic INT8, dan Uji Kecepatan CPU
| Parameter Pengukuran | Checkpoint PyTorch (`svara_hardened.pt`) | ONNX FP32 (`svara_hardened.onnx`) | ONNX Dynamic INT8 (`svara_hardened_int8.onnx`) |
| :--- | :---: | :---: | :---: |
| **Ukuran Berkas di Disk** | 360,25 MB | 360,34 MB | **90,87 MB** (**Kompresi 3,97x**) |
| **Format Bobot** | Floating-Point 32-bit | Floating-Point 32-bit | Integer 8-bit (`QInt8`) |
| **Disparitas Numerik Maksimal vs PyTorch** | Referensi (`0,0`) | - | **`0,000001`** ($\le 10^{-4}$, Status: **PASSED**) |
| **Latensi Live Tester 3 Klip (CPU Notebook)** | - | - | `2.098,9 ms`, `1.313,2 ms`, `1.751,7 ms` (**Mean `1.721,3 ms`**) |
| **Keyakinan Prediksi Live Tester (3 Klip Slang/Nyantai)** | - | - | **96,0%**, **95,9%**, **96,2%** (`3/3 MATCH`) |

Selain itu, pengujian inferensi CPU secara penuh pada 50 kueri lapangan nyata mencatat latensi rata-rata **`3.070,71 ms`** (~3,07 detik), persentil ke-95 **`4.838,53 ms`**, dan *Real-Time Factor* (**RTF**) sebesar **`1,2283`**. Pengurangan ukuran model sebesar **74,78%** (dari 360,34 MB ke 90,87 MB) terbukti tercapai dengan perbedaan numerik di bawah satu per sejuta (`0,000001`).

## 7.3 Pengujian Lapangan Nyata (*Real-World Field Test*)

Pengujian dunia nyata (*SVARA Real-World 5-Domain Field Test*) dilaksanakan pada tanggal **6 November 2026** (sebelum *full 10-epoch RTX 4060 retraining*) dan diuji ulang secara resmi pada tanggal **7 November 2026** (`2026-11-07T05:21:22Z`, tercatat pada `reports/real_world_field_test_results.json`) terhadap model final **`models/svara_hardened_int8.onnx`** menggunakan **50 kueri uji** yang tersebar merata pada 5 domain (10 kueri per domain) dan beragam variasi intonasi bicara (`colloquial`, `calm`, `rising_pitch`, `fast`, dan `formal`):

**Tabel 7.2** Perbandingan Uji Lapangan 50 Kueri Sebelum vs Sesudah Retraining Penuh RTX 4060
| Metrik Uji Lapangan | Sebelum Retraining Penuh (6 Nov 2026) | Sesudah Retraining Hardened Final (7 Nov 2026) | Peningkatan |
| :--- | :---: | :---: | :---: |
| **Total Sampel Uji** | 50 kueri | **50 kueri** | - |
| **Prediksi Tepat Sempurna (*Exact Match*)** | 39 / 50 (**78,00%**) | **46 / 50 (92,00%)** | **+14,00% (+7 kueri)** |
| **Acceptance Rate (`threshold = 0,65`)** | 96,00% | **100,00%** (50/50 diterima) | **+4,00%** |
| **Akurasi Domain Appliances / Media / System** | 60% / 80% / 90% | **100% / 100% / 100%** | Tuntas 30/30 |
| **Akurasi Slot Action (Keseluruhan)** | - | **100,00% (50/50 tepat)** | - |
| **Mean Latency / P95 Latency (CPU Final)** | - | **3.070,71 ms** / **4.838,53 ms** | RTF **`1,2283`** |

**Tabel 7.3** Rincian Akurasi per Domain & per Gaya Tutur pada Uji Lapangan 50 Kueri
| Kategori Breakdown | Sub-Kategori | Jumlah Tepat / Total | Akurasi (%) | Mean Latency (ms) |
| :--- | :--- | :---: | :---: | :---: |
| **Per Domain** | **Media** | 10 / 10 | **100,00%** | 2.856,60 ms |
| **Per Domain** | **Appliances (Robot Butler)** | 10 / 10 | **100,00%** | 2.775,02 ms |
| **Per Domain** | **System Language** | 10 / 10 | **100,00%** | 3.700,82 ms |
| **Per Domain** | **Climate (Suhu & AC)** | 9 / 10 | **90,00%** | 3.577,40 ms |
| **Per Domain** | **Lighting (Pencahayaan)** | 7 / 10 | **70,00%** | 2.443,71 ms |
| **Per Gaya Tutur** | `colloquial` (Santai/Slang) | 14 / 14 | **100,00%** | - |
| **Per Gaya Tutur** | `rising_pitch` (Nada Tanya Naik) | 8 / 8 | **100,00%** | - |
| **Per Gaya Tutur** | `fast` (Tempo Cepat) | 5 / 5 | **100,00%** | - |
| **Per Gaya Tutur** | `calm` (Nada Tenang) | 19 / 22 | **86,36%** | - |
| **Per Gaya Tutur** | `formal` (Baku) | 0 / 1 | **0,00%** | - |

*Analisis Rinci 4 Kasus Kegagalan (Error Analysis)*:
Dari 50 kueri lapangan, tepat 4 kasus mengalami kesalahan prediksi slot (keempatnya masih tepat 100% di slot `action`):
1. **Test ID 3** (`Lighting`, `calm`): *"Matikan semua lampu"* $\rightarrow$ Target: `(deactivate, lights, none)` | Prediksi: `(deactivate, music, none)` (Conf: `0,8253`).
2. **Test ID 9** (`Lighting`, `formal`): *"Padamin seluruh lampu rumah"* $\rightarrow$ Target: `(deactivate, lights, none)` | Prediksi: `(deactivate, music, none)` (Conf: `0,8253`).
3. **Test ID 10** (`Lighting`, `calm`): *"Lampu meja tolong dimatikan"* $\rightarrow$ Target: `(deactivate, lamp, none)` | Prediksi: `(deactivate, lights, none)` (Conf: `0,9290`).
4. **Test ID 18** (`Climate`, `calm`): *"Naikkan suhu seluruh ruangan"* $\rightarrow$ Target: `(increase, heat, none)` | Prediksi: `(increase, heat, washroom)` (Conf: `0,9111`).

Temuan ini sangat jelas: model terkuantisasi bekerja sempurna pada ujaran kolokial spesifik ruangan (`14/14 = 100%`), bernada naik (`8/8 = 100%`), dan bicara cepat (`5/5 = 100%`), namun masih memiliki kelemahan pada dua hal spesifik: (a) perintah dengan cakupan **universal (`location = none`)** berfrase *"semua/seluruh..."*, dan (b) batas pembeda tipis antara `lamp` (lampu meja spesifik) dengan `lights` (lampu ruangan umum).

---

# BAB 8. KESIMPULAN DAN SARAN

## 8.1 Kesimpulan
Berdasarkan perancangan arsitektur, eksperimen pelatihan, kuantisasi model, serta pengujian terisolasi dan lapangan yang tercatat pada proyek SVARA, disimpulkan lima hal utama:
1. Arsitektur *End-to-End SLU* `Wav2VecSLU` berbasis `facebook/wav2vec2-base` (94.414.007 parameter) dengan tiga kepala klasifikasi terpisah (`action`, `object`, `location`) mampu memetakan gelombang audio mentah 16 kHz menjadi 31 *intent* rumah pintar tanpa ketergantungan transkripsi teks perantara (ASR).
2. Audit dataset membuktikan bahwa benchmark standar FSC Split A mengalami 100% tumpang tindih kalimat antara data latih dan uji. Melalui pembangunan korpus **Balanced Bilingual 24K** yang lolos audit 8 dimensi *zero data leakage*, model utama `production_bilingual_w2v2` terbukti mampu menggeneralisasi frasa baru secara jujur dengan akurasi *Exact Match* **99,50%** pada *Unseen Indonesian Test*, **98,83%** pada *FSC English Test*, dan **99,14%** gabungan pada 3.600 sampel uji (serta **95,87%** pada FSC Split B1 5.670 sampel *unseen utterance*).
3. Retraining *Phase 14* menggunakan **5x *acoustic anchor injection*** dari 124 rekaman vokal manusia nyata Haikal di GPU RTX 4060 (PyTorch AMP FP16) mengkalibrasi model pada intonasi bahasa Indonesia baku, santai, dan *slang* dengan tingkat penyerapan validasi **100,00%** (Train Loss `4,7569` $\rightarrow$ `4,2130`, Val Loss `0,8038` $\rightarrow$ `0,7546`) serta uji *live slang/nyantai* mencapai keyakinan `95,9%–96,2%`.
4. Ekspor ke Universal ONNX dan kompresi *Dynamic INT8 Quantization* mereduksi ukuran model dari **360,34 MB menjadi 90,87 MB** (**kompresi 3,97x lipat**) dengan deviasi numerik maksimal **`0,000001`** ($\le 10^{-4}$ **PASSED**), memungkinkan eksekusi penuh di CPU lokal tanpa GPU.
5. Pengujian lapangan 50 kueri nyata menggunakan model `svara_hardened_int8.onnx` mencatat akurasi *Exact Match* **92,00%** (46/50 tepat, slot `action` 100% tepat, gaya tutur kolokial `14/14 = 100%`), *acceptance rate* **100,00%** (`threshold = 0,65`), dan latensi rata-rata **3.070,71 ms** (RTF `1,2283`), yang telah terintegrasi penuh dengan backend FastAPI dan simulator Web 3D Three.js.

## 8.2 Saran Pengembangan
1. **Pengayaan Data Frasa Universal (`location = none`) & Pemisahan `lamp` vs `lights`**: Berdasarkan temuan 4 error pada uji lapangan, pelatihan berikutnya perlu memperbanyak contoh kalimat Indonesia berimbuhan *"semua/seluruh..."* serta memperkuat kontras konteks antara *lampu meja* (`lamp`) dan *lampu ruangan* (`lights`).
2. **Deteksi Kata Pemicu Mandiri (*On-Device Wake-Word*)**: Menambahkan modul deteksi kata pemicu ringan (misal *"Halo SVARA"*) agar interaksi tidak lagi bergantung pada tombol tekan *Spacebar Push-to-Talk*.
3. **Kalibrasi Ambang Penolakan pada Speech Out-of-Domain (OOD) & Deployment Edge**: Menambah pengujian sistematis terhadap kalimat di luar domain rumah pintar (percakapan bebas) untuk menguji sensitivitas nilai `threshold = 0,65`, serta menguji penyebaran pada perangkat papan tunggal (*single-board computer*) seperti Raspberry Pi 5.

---

# DAFTAR PUSTAKA

[1] L. Lugosch, M. Ravanelli, P. Ignoto, V. S. Tomar, and Y. Bengio, "Speech Model Pre-training for End-to-End Spoken Language Understanding," in *Proc. Interspeech 2019*, Graz, Austria, Sep. 2019, pp. 814–818, doi: 10.21437/Interspeech.2019-2396.

[2] A. Baevski, H. Zhou, W.-N. Hsu, and M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," in *Advances in Neural Information Processing Systems (NeurIPS 2020)*, vol. 33, Dec. 2020, pp. 12449–12460.

[3] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is All You Need," in *Advances in Neural Information Processing Systems (NIPS 2017)*, vol. 30, Long Beach, CA, USA, Dec. 2017, pp. 5998–6008.

[4] E. Bastianelli, A. Vanzo, P. Swietojanski, and O. Rieser, "SLURP: A Spoken Language Understanding Resource Package," in *Proc. 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, Nov. 2020, pp. 7252–7262, doi: 10.18653/v1/2020.emnlp-main.588.

[5] M. Radfar, A. Mouchtaris, and S. Kunzmann, "End-to-End Spoken Language Understanding with Dual-Attention Mechanism and Noise Augmentation," in *Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, Barcelona, Spain, May 2020, pp. 7979–7983.

[6] D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition," in *Proc. Interspeech 2019*, Graz, Austria, Sep. 2019, pp. 2613–2617.

[7] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in *Proc. International Conference on Learning Representations (ICLR 2019)*, New Orleans, LA, USA, May 2019.

[8] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. 3rd International Conference on Learning Representations (ICLR 2015)*, San Diego, CA, USA, May 2015.

[9] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "Librispeech: An ASR Corpus Based on Public Domain Audio Books," in *Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, South Brisbane, QLD, Australia, Apr. 2015, pp. 5206–5210.

[10] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 770–778.

[11] S. Latif, R. Rana, S. Khalifa, R. Jurdak, J. Epps, and B. W. Schuller, "Survey of Deep Learning on Mobile and Resource-Constrained Devices," in *IEEE Communications Surveys & Tutorials*, vol. 25, no. 1, pp. 548–579, 1st Quart., 2023.

[12] Microsoft Corporation, "ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator," GitHub Repository, 2024. [Online]. Available: https://github.com/microsoft/onnxruntime.

[13] P. Warden and M. Situnayake, *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers*, 1st ed. Sebastopol, CA, USA: O'Reilly Media, 2019.

[14] T. Wolf et al., "Transformers: State-of-the-Art Natural Language Processing," in *Proc. 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, Oct. 2020, pp. 38–45.

[15] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT 2019*, Minneapolis, MN, USA, Jun. 2019, pp. 4171–4186.

---

# LAMPIRAN

## Lampiran A — Source Code
Cuplikan inti telah disajikan pada Sub-bab 5.3, sedangkan keseluruhan kode sumber terorganisasi pada modul `src/svara/` (`data/audio.py`, `models/wav2vec_slu.py`, `serve/app.py`, `serve/inference.py`, `serve/device_state.py`), skrip CLI (`scripts/`), notebook eksperimen (`notebooks/`), 27 berkas pengujian (`tests/`), dan antarmuka Web 3D (`web/`).

## Lampiran B — Dataset (Daftar 31 Intent Kanonikal & Aset Visual)
1. `activate lamp none` — Menyalakan lampu meja.
2. `activate lights bedroom` — Menyalakan lampu kamar tidur.
3. `activate lights kitchen` — Menyalakan lampu dapur.
4. `activate lights none` — Menyalakan lampu utama/semua lampu.
5. `activate lights washroom` — Menyalakan lampu kamar mandi.
6. `activate music none` — Menyalakan pemutar musik.
7. `bring juice none` — Meminta pengantaran jus.
8. `bring newspaper none` — Meminta pengambilan koran.
9. `bring shoes none` — Meminta pengantaran sepatu.
10. `bring socks none` — Meminta pengantaran kaus kaki.
11. `change language Chinese` — Mengubah bahasa sistem ke Mandarin.
12. `change language English` — Mengubah bahasa sistem ke Inggris.
13. `change language German` — Mengubah bahasa sistem ke Jerman.
14. `change language Korean` — Mengubah bahasa sistem ke Korea.
15. `change language none` — Mengatur bahasa sistem.
16. `deactivate lamp none` — Mematikan lampu meja.
17. `deactivate lights bedroom` — Mematikan lampu kamar tidur.
18. `deactivate lights kitchen` — Mematikan lampu dapur.
19. `deactivate lights none` — Mematikan lampu utama/semua lampu.
20. `deactivate lights washroom` — Mematikan lampu kamar mandi.
21. `deactivate music none` — Menghentikan pemutar musik.
22. `decrease heat bedroom` — Menurunkan suhu kamar tidur.
23. `decrease heat kitchen` — Menurunkan suhu dapur.
24. `decrease heat none` — Menurunkan suhu ruangan umum.
25. `decrease heat washroom` — Menurunkan suhu kamar mandi.
26. `decrease volume none` — Mengecilkan volume audio.
27. `increase heat bedroom` — Menaikkan suhu kamar tidur.
28. `increase heat kitchen` — Menaikkan suhu dapur.
29. `increase heat none` — Menaikkan suhu ruangan umum.
30. `increase heat washroom` — Menaikkan suhu kamar mandi.
31. `increase volume none` — Membesarkan volume audio.

### Aset Visual Eksperimen (`reports/figures/`)
* `eda_audio_spectrogram_examples.png`, `eda_clips_per_speaker.png`, `eda_demographic_distribution.png`, `eda_duration_histogram.png`, `eda_intents_distribution.png`, `eda_slots_distribution.png`, `eda_split_overlap_comparison.png`, dan `training_convergence_curves.png`.
* **Antarmuka Web & 3D Digital Twin (`web/`)**: Tampilan 2D Floor Plan, 3D Home View, serta FPP 3D Walkthrough (WASD + Mouse 360° + Spacebar Push-to-Talk).

## Lampiran C — Training Log
* `reports/runs/production_bilingual_w2v2/train_log.csv`, `reports/metrics/summary.json`, `reports/tables/table_ablation.md`, `reports/real_world_field_test_results.json`, dan `notebooks/04_hardened_acoustic_anchor_training.ipynb`.

## Lampiran D — GitHub Repository
* **Tautan Resmi**: `https://github.com/YogUNI/SVARA`
* **Artifact Model Deployment**: `models/svara_hardened_int8.onnx` (90,87 MB) & `models/svara_hardened_int8.meta.json`.

## Lampiran E — Video Demonstrasi
* **Tautan Video Demonstrasi Tim**: [Isikan Tautan Video Demonstrasi Tim]
