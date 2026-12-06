# DOKUMEN MASTER LAPORAN TUGAS BESAR — BAGIAN 1 (IDENTITAS, ABSTRAK, BAB 1 s.d. BAB 4)

> **Catatan Integritas Data**: Seluruh angka metrik, konfigurasi hyperparameter, dan spesifikasi sistem pada dokumen ini disinkronkan langsung dari artefak log resmi (`reports/`, `models/`, `src/`, `notebooks/04_hardened_acoustic_anchor_training.ipynb`) tanpa rekayasa atau pembulatan sepihak.

---

## IDENTITAS PROYEK
* **Judul Proyek**: SVARA: Pengembangan Sistem Spoken Language Understanding Berbasis Arsitektur Wav2Vec 2.0 Multi-Head Classifier untuk Pengendalian Perangkat Rumah Pintar Bilingual Real-Time
* **Nama Mahasiswa**: 
  1. Yoga Gusti Rachmadi (Lead Machine Learning Engineer, Training, Quantization, Backend FastAPI, & Frontend 3D Smart Home)
  2. Muhammad Vicky Haikal (Acoustic Data Engineer, 124 Rekaman Vokal Manusia Asli, QA Web Demo, & Field Testing)
* **NIM**: 
  1. [Isikan NIM Yoga]
  2. [Isikan NIM Haikal]
* **Program Studi**: Teknik Informatika
* **Fakultas**: Ilmu Komputer
* **Perguruan Tinggi**: Universitas Mercu Buana
* **Mata Kuliah**: Pembelajaran Mendalam (*Deep Learning*)
* **Dosen Pengampu**: [Isikan Nama Dosen Pengampu & Gelar]
* **Semester / Tahun Akademik**: Ganjil / 2026–2027
* **Tautan Repositori GitHub**: https://github.com/YogUNI/SVARA
* **Tautan Video Demonstrasi**: [Isikan Tautan Video YouTube/Drive]

---

## ABSTRAK

Sistem kendali rumah pintar berbasis suara konvensional umumnya mengandalkan arsitektur berjenjang (*cascaded*) dua tahap, yaitu *Automatic Speech Recognition* (ASR) untuk mengubah sinyal audio menjadi teks, diikuti modul *Natural Language Understanding* (NLU) untuk mengekstraksi maksud pengguna (*intent*). Pendekatan berjenjang ini rentan terhadap perambatan galat (*error propagation*), latensi komputasi ganda, hilangnya isyarat akustik paralinguistik, serta konsumsi sumber daya yang berat pada perangkat lokal. Penelitian ini mengembangkan **SVARA** (*Smart Voice Assistant for Residential Automation*), sebuah sistem *End-to-End Spoken Language Understanding* (E2E SLU) yang memetakan gelombang wicara mentah 16 kHz langsung ke dalam tiga slot semantik rumah pintar (*action*, *object*, *location*) secara simultan menggunakan arsitektur *multi-head classification*.

Model dibangun di atas representasi akustik *self-supervised* `facebook/wav2vec2-base` (94.414.007 parameter) dengan *feature encoder* konvolusi yang dibekukan, 12 lapisan Transformer, *masked mean pooling*, dan tiga kepala klasifikasi linear terpisah untuk 31 *intent* kanonikal. Audit terhadap dataset acuan *Fluent Speech Commands* (FSC) menunjukkan bahwa 100% kalimat uji pada pemisahan standar (Split A) muncul dalam data latih. Oleh karena itu, dibangun korpus seimbang dwibahasa (*balanced bilingual*) sebanyak 24.000 klip wicara (12.000 bahasa Indonesia dan 12.000 bahasa Inggris) dengan pemisahan ketat *strict unseen-utterance* untuk bahasa Indonesia dan *speaker-disjoint* untuk bahasa Inggris, yang terverifikasi lolos 8 dimensi audit *zero data leakage*. Pada evaluasi terisolasi 3.600 sampel uji *unseen*, model `production_bilingual_w2v2` mencapai akurasi *Exact Match* sebesar **99,50%** (Unseen Indonesian Test, 1.800 sampel), **98,83%** (FSC English Test, 1.800 sampel), dan **99,14%** secara gabungan (Macro F1 99,14%), sedangkan pada pemisahan keras FSC Split B1 (5.670 sampel) mencapai **95,87%** (dibandingkan 0,83% pada kondisi tanpa pelatihan/inisialisasi acak). Untuk mengatasi celah domain intonasi santai dan gaul (*slang*), dilakukan *Phase 14 Acoustic Anchor Retraining* selama 10 *epoch* dengan PyTorch AMP FP16 di GPU NVIDIA GeForce RTX 4060 menggunakan 2.790 sampel (2.170 sintetis ditambah 5x *oversampling* dari 124 rekaman vokal manusia nyata milik Haikal), mencapai konvergensi kalibrasi anchor sebesar **100,00%** (Train Loss `4,7569` $\rightarrow$ `4,2130`, Val Loss `0,8038` $\rightarrow$ `0,7546`). Graf model kemudian diekspor ke ONNX FP32 (360,34 MB) dan dikuantisasi dengan *Dynamic INT8 Quantization* menjadi **90,87 MB** (kompresi **3,97x**) dengan selisih numerik maksimal `0,000001` ($\le 10^{-4}$). Pada pengujian lapangan nyata (*real-world field test*) terhadap 50 kueri audio di luar data latih menggunakan model `svara_hardened_int8.onnx`, sistem meraih akurasi *Exact Match* **92,00%** (46/50 tepat), *acceptance rate* **100,00%** (ambang batas `0,65`), serta latensi rata-rata **3.070,71 ms** (RTF `1,2283`) pada CPU server yang terhubung dengan antarmuka rumah pintar 3D interaktif.

**Kata kunci**: *Spoken Language Understanding*, *End-to-End SLU*, *wav2vec 2.0*, *Multi-Head Classification*, Rumah Pintar, Kuantisasi Dinamis INT8, *Acoustic Anchor*.

---

## ABSTRACT

*Conventional voice-controlled smart home systems predominantly employ a cascaded two-stage pipeline: Automatic Speech Recognition (ASR) to transcribe acoustic waveforms into text, followed by a Natural Language Understanding (NLU) module to extract semantic intent. This cascaded design suffers from cumulative error propagation, dual-model latency, loss of acoustic paralinguistic cues, and high memory footprints unsuitable for local CPU execution. This study presents SVARA (Smart Voice Assistant for Residential Automation), an End-to-End Spoken Language Understanding (E2E SLU) system that directly maps raw 16 kHz speech waveforms into three concurrent smart-home semantic slots (action, object, location) via an isolated multi-head classification architecture.*

*The proposed model leverages self-supervised speech representations from `facebook/wav2vec2-base` (94,414,007 parameters) comprising a frozen convolutional feature encoder, 12 Transformer encoder layers, masked mean pooling, and three linear slot heads covering 31 canonical intents. Auditing the Fluent Speech Commands (FSC) reference benchmark revealed that 100% of test phrases in the standard Split A overlap with training phrases. To ensure rigorous generalization testing, a balanced bilingual corpus of 24,000 utterances (12,000 Indonesian and 12,000 English clips) was engineered using strict unseen-utterance isolation for Indonesian and speaker-disjoint isolation for English, passing an 8-dimension zero-data-leakage audit. On 3,600 strictly unseen test utterances, the `production_bilingual_w2v2` model achieved 99.50% Exact Match on Unseen Indonesian (1,800 clips), 98.83% on FSC English (1,800 clips), and 99.14% combined (Macro F1 99.14%), while achieving 95.87% on the strict FSC Split B1 unseen-utterance benchmark (5,670 clips, vs. 0.83% untrained initialization). To bridge the synthetic-to-human prosody gap for casual and slang Indonesian speech, Phase 14 Acoustic Anchor Retraining was executed over 10 epochs using PyTorch AMP FP16 on an NVIDIA GeForce RTX 4060 GPU across 2,790 training samples (2,170 synthetic utterances plus 5x oversampling of 124 real human voice recordings), achieving 100.00% anchor domain calibration accuracy (Train Loss `4.7569` to `4.2130`, Val Loss `0.8038` to `0.7546`). The model was exported to ONNX FP32 (360.34 MB) and compressed via Dynamic INT8 Quantization down to 90.87 MB (3.97x reduction) with a maximum numerical parity delta of `0.000001`. Under a 50-query real-world field test using `svara_hardened_int8.onnx`, the system achieved 92.00% Exact Match (46/50 correct), 100.00% acceptance rate (confidence threshold `0.65`), and a mean CPU inference latency of 3,070.71 ms (RTF `1.2283`), integrated with a FastAPI microservice and a 3D Three.js smart home simulator.*

*Keywords: Spoken Language Understanding, End-to-End SLU, wav2vec 2.0, Multi-Head Classification, Smart Home, Dynamic INT8 Quantization, Acoustic Anchor.*

---

# BAB 1. PENDAHULUAN

## 1.1 Latar Belakang
Perkembangan teknologi Internet of Things (IoT) dan hunian cerdas (*smart home*) telah mengubah interaksi manusia dengan perangkat rumah tangga seperti sistem pencahayaan, pengatur suhu ruangan (*air conditioner*), pemutar audio, hingga asisten pengantaran rumah tangga. Meskipun kendali melalui aplikasi telepon pintar sudah umum digunakan, interaksi layar sentuh tetap kurang praktis saat pengguna berada dalam kondisi *hands-busy* atau *eyes-busy*, misalnya ketika sedang memasak di dapur atau beristirahat di kamar tidur. Antarmuka suara (*voice user interface*) menawarkan mekanisme kontrol yang jauh lebih alami, cepat, dan ramah aksesibilitas.

Sebagian besar asisten suara konvensional dibangun memakai arsitektur pipa berjenjang (*cascaded pipeline*), yaitu modul *Automatic Speech Recognition* (ASR) yang terlebih dahulu menerjemahkan sinyal suara menjadi teks, lalu diteruskan ke modul *Natural Language Understanding* (NLU) untuk membaca maksud perintah. Walaupun populer, paradigma berjenjang memiliki tiga keterbatasan mendasar:
1. **Perambatan Galat (*Error Propagation*)**: Kesalahan transkripsi fonem pada modul ASR akibat derau ruangan (*ambient noise*) atau pelafalan lokal langsung menyebabkan modul NLU memprediksi maksud perintah yang keliru.
2. **Hilangnya Informasi Akustik Paralinguistik**: Konversi audio menjadi teks menghapus informasi intonasi, tempo, dan penekanan suara yang sebenarnya membantu membedakan gaya perintah.
3. **Beban Komputasi dan Ketergantungan Cloud**: Menjalankan dua model terpisah (ASR dan NLU) membutuhkan memori besar, latensi lebih tinggi, serta umumnya bergantung pada peladen awan (*cloud server*) yang berisiko terhadap privasi percakapan domestik.

Sebagai solusi atas masalah tersebut, paradigma *End-to-End Spoken Language Understanding* (E2E SLU) memetakan gelombang audio mentah secara langsung menjadi slot maksud (*audio-to-intent*) tanpa tahap transkripsi teks perantara. Kemajuan *self-supervised speech representation* seperti wav2vec 2.0 (Baevski et al., 2020) memungkinkan jaringan saraf tiruan mempelajari struktur fonetik universal dari ratusan jam audio tak berlabel, sehingga sangat efektif diadaptasi untuk tugas kendali suara (*downstream fine-tuning*).

Namun, penerapan riset E2E SLU di lingkungan rumah tangga Indonesia menghadapi tiga tantangan nyata:
1. **Bias Evaluasi Benchmark Standar**: Audit awal kami terhadap dataset acuan global *Fluent Speech Commands* (FSC) (Lugosch et al., 2019) menemukan bahwa **100% kalimat uji pada pemisahan standar (Split A) juga muncul dalam himpunan data latih** (248 dari 248 frasa unik tumpang tindih). Akurasi tinggi pada split standar belum membuktikan model mampu memahami kalimat baru yang belum pernah didengar.
2. **Keterbatasan Bahasa & Gaya Tutur Lokal**: Korpus FSC murni berbahasa Inggris formal penutur Amerika Utara. Sebaliknya, pengguna di Indonesia berkomunikasi secara campuran dengan ragam bahasa formal (*baku*), santai (*nyantai*), maupun bahasa percakapan sehari-hari (*slang/colloquial* seperti *"idupin lampu"*, *"matiin musik dong"*).
3. **Kesiapan Produksi di CPU Standar**: Model Transformer audio dalam format FP32 berukuran sekitar 360 MB terlalu berat untuk dijalankan secara lokal tanpa GPU, sehingga memerlukan kompresi model yang teruji menjaga presisi numeriknya.

Penelitian ini merancang dan mengimplementasikan **SVARA** (*Smart Voice Assistant for Residential Automation*), sistem E2E SLU dwibahasa (Indonesia–Inggris) berbasis wav2vec 2.0 dengan tiga kepala klasifikasi terpisah (*action*, *object*, *location*), korpus terisolasi bebas kebocoran data, penguatan vokal manusia nyata (*acoustic anchor*), kuantisasi *Dynamic INT8* (90,87 MB), serta integrasi penuh ke backend FastAPI dan simulator rumah pintar 3D.

## 1.2 Rumusan Masalah
Berdasarkan latar belakang tersebut, rumusan masalah dalam tugas besar ini adalah:
1. Bagaimana merancang arsitektur model E2E SLU berbasis `wav2vec 2.0` dengan kepala klasifikasi jamak (*multi-head classifier*) untuk memprediksi slot *action*, *object*, dan *location* secara simultan langsung dari sinyal audio mentah?
2. Bagaimana membangun korpus perintah rumah pintar dwibahasa (Indonesia–Inggris) berkapasitas 24.000 klip yang lolos audit bebas kebocoran data (*zero data leakage*) pada pengujian tuturan baru (*unseen utterance*) dan penutur baru (*speaker-disjoint*)?
3. Bagaimana mengatasi celah akustik (*domain gap*) antara audio sintetis TTS dan rekaman suara manusia Indonesia nyata (ragam baku, santai, dan *slang*) melalui strategi *acoustic anchor injection*?
4. Bagaimana mengekspor dan mengompresi model SLU melalui ONNX *Dynamic INT8 Quantization* tanpa menurunkan presisi numerik maupun akurasi klasifikasi?
5. Sejauh mana keandalan model terkuantisasi saat diuji pada kondisi lapangan nyata (*real-world field test*) serta diintegrasikan ke dalam antarmuka kendali rumah pintar 3D berbasis web?

## 1.3 Tujuan Proyek
Tujuan yang hendak dicapai dalam proyek SVARA ini meliputi:
1. Mengimplementasikan arsitektur `Wav2VecSLU` berbasis `facebook/wav2vec2-base` untuk mengklasifikasikan 6 kelas *action*, 14 kelas *object*, dan 4 kelas *location* (31 *intent* kanonikal rumah pintar).
2. Membangun korpus dwibahasa SVARA 24.000 klip (12.000 bahasa Indonesia + 12.000 bahasa Inggris FSC) serta memvalidasinya menggunakan audit formal 8 dimensi *zero data leakage*.
3. Melakukan pematangan model tahap akhir (*Phase 14 Acoustic Anchor Retraining*) menggunakan 124 rekaman vokal biologis penutur Indonesia agar model adaptif terhadap intonasi alami dan ragam bahasa sehari-hari.
4. Melakukan ekspor model ke format Universal ONNX FP32 dan kuantisasi *Dynamic INT8* dengan rasio kompresi tinggi serta disparitas numerik $\le 10^{-4}$ terhadap PyTorch.
5. Mengintegrasikan engine inferensi ONNX INT8 ke dalam peladen FastAPI dan aplikasi web React + Three.js *3D First-Person Walkthrough*, kemudian mengevaluasi akurasi serta latensinya melalui pengujian lapangan nyata 50 kueri.

## 1.4 Manfaat Proyek
* **Manfaat Akademis**:
  1. Memberikan bukti empiris perbandingan pemisahan data standar vs *unseen-utterance* pada sistem E2E SLU dwibahasa, sekaligus memetakan batasan nyata antara akurasi kalibrasi *anchor*, uji terisolasi laboratorium, dan uji lapangan riil.
  2. Menunjukkan efektivitas pemodelan *self-supervised learning* audio lintas bahasa untuk perintah rumah pintar berbahasa Indonesia kolokial.
* **Manfaat Praktis**:
  1. **Efisiensi Perangkat Keras**: Model INT8 berukuran **90,87 MB** dapat berjalan sepenuhnya secara lokal pada CPU standar tanpa ketergantungan GPU atau biaya *cloud API*.
  2. **Keamanan & Privasi**: Seluruh pemrosesan sinyal suara berlangsung di peladen lokal sehingga rekaman suara penghuni rumah tidak dikirim ke pihak ketiga.
  3. **Pengalaman Pengguna Alami**: Mendukung instruksi suara bahasa Indonesia formal, santai, maupun bahasa Inggris dalam satu mesin terpadu dengan simulasi visual 3D interaktif.

---

# BAB 2. STUDI LITERATUR

## 2.1 Teori Dasar

### 2.1.1 End-to-End Spoken Language Understanding (E2E SLU)
*Spoken Language Understanding* bertugas memetakan urutan sinyal akustik wicara $X = (x_1, x_2, \dots, x_T)$ menjadi representasi semantik terstruktur $Y$. Dalam formulasi slot rumah pintar (Lugosch et al., 2019), keluaran semantik direpresentasikan sebagai tiga atribut:
$$Y = (\text{action}, \text{object}, \text{location})$$
Pada arsitektur berjenjang (*cascaded*), distribusi probabilitas diestimasi secara terpisah melalui transkripsi perantara $\hat{W} = \arg\max_W P(W \mid X)$ dan klasifikasi teks $\hat{Y} = \arg\max_Y P(Y \mid \hat{W})$. Sebaliknya, arsitektur *End-to-End SLU* mengestimasi posterior semantik langsung dari audio:
$$\hat{Y} = \arg\max_Y P(Y \mid X)$$
Dengan menghilangkan teks $\hat{W}$ sebagai bottleneck, proses propagasi gradien saat pelatihan mengoptimasi fitur akustik secara langsung untuk meminimalkan kesalahan prediksi semantik.

### 2.1.2 Wav2Vec 2.0 sebagai Backbone Akustik
Wav2Vec 2.0 (Baevski et al., 2020) mempelajari representasi wicara kontekstual secara *self-supervised* dari gelombang suara mentah melalui tiga komponen utama:
1. **Convolutional Feature Encoder**: Tujuh blok konvolusi 1D temporal yang memproyeksikan sinyal audio 16 kHz menjadi urutan vektor fitur laten $Z = (z_1, \dots, z_{T'})$ dengan dimensi 512 setiap rentang ~20 ms. Pada tahap *fine-tuning* SLU, bobot konvolusi ini dibekukan (*frozen feature encoder*) agar fitur fonetik dasar tetap stabil.
2. **Transformer Context Network**: Terdiri atas **12 lapisan Transformer encoder** dengan *hidden size* $d = 768$, **12 *attention heads***, dan lapisan *feed-forward* berdimensi 3.072 (Vaswani et al., 2017). Jaringan ini menangkap ketergantungan konteks akustik jangka panjang di seluruh durasi ucapan:
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
3. **Quantization Module (Pre-training)**: Mengubah representasi laten kontinu menjadi unit diskret saat pra-latih menggunakan *Gumbel-Softmax* dengan *contrastive loss* pada audio LibriSpeech 960 jam. Bobot *quantizer* ini dilepas saat tahap klasifikasi hilir (*downstream classification*).

### 2.1.3 Normalisasi Sinyal, Filter Bandpass, dan VAD Anti-Clipping
Sinyal mikrofon di dunia nyata kerap tercampur dengung frekuensi rendah (getaran mekanik/AC di bawah 80 Hz) dan desis elektronik frekuensi tinggi. Penggunaan filter *Butterworth bandpass* orde ke-2 (*zero-phase `filtfilt`*) pada rentang pita vokal manusia **80 Hz – 7.500 Hz** membersihkan noise non-wicara tanpa menggeser fasa sinyal. Selanjutnya, energi wicara distandardisasi menggunakan *Adaptive RMS Normalization* pada target **-20,0 dBFS** dengan pembatas penguatan (*max gain clamp* `30,0 dB`) dan pembatas puncak (*peak limiting*) $\le 1,0$. Untuk memotong bagian hening awal/akhir secara aman, digunakan *Dual-Threshold Energy VAD* (`vad_start = -32,0 dBFS`, `vad_stop = -48,0 dBFS`) disertai bantalan pengaman (*padding*) **250 ms** agar konsonan letup awal (`/k/`, `/t/`, `/p/`) dan akhiran nama ruangan tidak terpotong.

### 2.1.4 Dynamic INT8 Quantization pada ONNX Runtime
*Dynamic Quantization* mengonversi matriks bobot (*weights*) dari format floating-point 32-bit (FP32) menjadi integer bertanda 8-bit (`QInt8`) melalui pemetaan skala linier:
$$q = \text{round}\left(\frac{x}{S}\right) + Z$$
dengan faktor skala $S$ dan *zero-point* $Z$. Bobot matriks lini linear/Transformer dikuantisasi secara statis ke INT8, sedangkan aktivasi dikuantisasi secara dinamis ketika inferensi berjalan di CPU. Hal ini mengurangi jejak ukuran berkas dan memori RAM hingga hampir 4x lipat sambil menjaga keluaran logits sedekat mungkin dengan grafik FP32.

## 2.2 Penelitian Terkait
1. **Lugosch et al. (2019)** merilis *Fluent Speech Commands* (FSC) yang berisi 30.043 rekaman audio perintah rumah pintar (97 penutur, 248 frasa) serta membuktikan keunggulan pre-training fonem pada model E2E SLU hingga mencapai akurasi ~98,8% pada pemisahan standar. Namun, pemisahan standar FSC mengizinkan kalimat yang sama muncul di data latih dan uji.
2. **Bastianelli et al. (2020)** memperkenalkan korpus *SLURP* dan memperlihatkan bahwa arsitektur berjenjang ASR+NLU mengalami penurunan kinerja tajam pada kondisi derau akustik nyata akibat kegagalan transkripsi kata kunci.
3. **Baevski et al. (2020)** membuktikan melalui wav2vec 2.0 bahwa representasi *self-supervised* yang dilatih pada audio mentah mampu menyamai atau melampaui sistem berlabel ribuan jam meski di-*fine-tune* dengan jumlah data berlabel yang jauh lebih kecil.
4. **Radfar et al. (2020)** menunjukkan bahwa teknik augmentasi akustik seperti *SpecAugment* dan simulasi gema ruangan (*Room Impulse Response* / *Schroeder Reverb*) sangat penting untuk mencegah model E2E SLU mengalami *overfitting* pada rekaman bersih studio.

## 2.3 Research Gap
Dari telaah literatur dan audit empiris, terdapat empat kesenjangan riset yang dijawab oleh SVARA:
1. **Ilusi Generalisasi pada Benchmark FSC Split A**: Audit kami pada `reports/data_audit.json` membuktikan **100% kalimat uji Split A FSC (3.793 klip, 248 frasa) juga ada di data latih**. Penelitian ini memaksa validasi ketat berbasis *unseen-utterance* (kalimat uji tidak pernah terlihat di pelatihan) dan *speaker-disjoint* (penutur uji terpisah total).
2. **Ketiadaan Korpus SLU Rumah Pintar Dwibahasa Indonesia–Inggris Terstruktur**: Belum ada korpus publik perintah rumah pintar yang menyetarakan variasi bahasa Indonesia formal, santai, dan *slang* dengan 31 *intent* standar FSC secara seimbang (*balanced bilingual*).
3. **Kesenjangan Akustik Sintetis vs Suara Manusia Nyata**: Model yang dilatih hanya dengan TTS sintetis berisiko gagal mengenali prosodi alami manusia Indonesia. Diperlukan penguatan berbasis *acoustic anchor* vokal biologis nyata.
4. **Kurangnya Validasi Kompresi Produksi & Uji Lapangan Jujur**: Banyak penelitian berhenti pada model FP32 di GPU tanpa memverifikasi paritas numerik INT8 pada CPU serta tanpa melaporkan rincian kasus kegagalan pada uji lapangan langsung di lingkungan bising.

---

# BAB 3. DATASET DAN PERANCANGAN SISTEM

## 3.0 Kronologi Evolusi Rekayasa Dataset: Dari FSC Inggris ke Suara Manusia Indonesia Nyata
Pengembangan data SVARA melalui lima babak evolusi empiris yang terdokumentasi di repositori proyek:
1. **Babak 1 — Dataset Awal Penugasan (Bahasa Inggris FSC & Audit Kebocoran)**: Proyek berawal dari penugasan dosen menggunakan dataset standar *Fluent Speech Commands* (FSC, 30.043 klip audio berbahasa Inggris). Audit awal (`reports/data_audit.json`) mengungkap dua kendala mendasar: seluruh kalimat uji di split standar (Split A) muncul di data latih (*100% phrase overlap*), dan sistem hanya memahami bahasa Inggris formal sehingga belum relevan bagi pengguna rumah tangga di Indonesia.
2. **Babak 2 — Pencarian Dataset Indonesia & Strategi Awal Neural TTS (`Edge-TTS`)**: Karena belum tersedianya korpus SLU rumah pintar publik berbahasa Indonesia yang terpetakan ke 31 *intent* kanonikal FSC (terlebih untuk gaya santai dan *slang* seperti *"nyalain"*, *"matiin"*, *"dong"*), tim membangun korpus teks Indonesia sendiri dan melakukan **sintesis suara (*Text-to-Speech*)** menggunakan *Microsoft Edge Neural TTS* (`id-ID-ArdiNeural` untuk vokal pria dan `id-ID-GadisNeural` untuk vokal wanita) pada `scripts/synthesize_indonesian_dataset.py` menghasilkan himpunan `data/synthetic_indonesian`. Uji model bilingual pertama (`bilingual_indonesian_w2v2`) mencapai **81,94%** pada 155 sampel uji Indonesia.
3. **Babak 3 — Ekspansi Korpus 4.495 Frasa, Augmentasi Akustik 26.970 Klip, & Bilingual 24K**: Leksikon kolokial diperluas menjadi **4.495 frasa unik** (145 frasa/intent), disintesis paralel (`synthesize_massive_indonesian.py`) menjadi **8.990 klip TTS bersih**, lalu diaugmentasi lingkungan nyata (*Schroeder room reverb*, filter mikrofon laptop, derau kipas/AC `SNR 16–26 dB`, serta *speed perturbation* `0,92x–1,08x`) menjadi **26.970 klip teraugmentasi**. Integrasi dengan FSC Inggris melahirkan korpus **Balanced Bilingual 24K** (**12.000 ID + 12.000 EN**) yang mendorong akurasi uji terisolasi Indonesia dari **81,94%** $\rightarrow$ **92,26%** (*robust*) $\rightarrow$ **99,50%** (*production bilingual*).
4. **Babak 4 — Benturan Dunia Nyata (*The Synthetic Prosody Trap*)**: Saat diuji langsung memakai mikrofon laptop, terungkap fenomena *Synthetic Prosody Trap* (`docs/14_ROADMAP_PEMATANGAN_DEEP_LEARNING_REAL_WORLD.md`): model yang terlatih pada suara TTS Ardi (`~115–125 Hz`) dan Gadis (`~210–230 Hz`) cenderung menuntut pelafalan datar menyerupai robot TTS, serta frontend sempat memotong audio pada batas `3,5 detik` sehingga kata lokasi di ujung kalimat sering terpotong. Pengujian lapangan 50 kueri nyata sebelum pematangan penuh sempat tertahan di angka **78,00%** (39/50).
5. **Babak 5 — Pematangan Real-World (Phase 11–14: GPU Pitch Shift + 124 Rekaman Suara Asli Haikal)**: Tim memperbaiki *signal hygiene* (`3,5s -> 5,0s`, VAD `-48 dBFS` + padding `250 ms`), menggeser nada **8.990 klip TTS** ke 10 profil vokal manusia (`101–262 Hz`) di GPU RTX 4060, dan menyuntikkan **124 rekaman suara biologis manusia nyata** oleh **Haikal** (ragam *baku*, *nyantai*, dan *slang*) sebagai **Acoustic Anchor** (`5x oversampling`). Pematangan ini berhasil mendongkrak akurasi uji lapangan 50 kueri nyata dari **78,00%** melonjak menjadi **92,00%** (46/50).

## 3.1 Deskripsi Dataset

### 3.1.1 Dataset Acuan Fluent Speech Commands (FSC)
Audit integritas terhadap korpus mentah FSC pada `reports/data_audit.json` memverifikasi jumlah tepat sesuai literatur: **30.043 berkas WAV** (Train `23.132`, Valid `3.118`, Test `3.793`, *missing files* = `0`). Seluruh audio berformat **16.000 Hz, 1 channel (mono)** dengan rata-rata durasi `2,17 detik` (min `1,37 s`, max `4,52 s`). Namun, audit silang menunjukkan 248 frasa unik pada data uji seluruhnya terdapat di data latih (`test_utterances_in_train_pct = 100.0%`).

### 3.1.2 Korpus Ekspansi Bahasa Indonesia & Korpus Balanced Bilingual 24K
Untuk menghadirkan kapabilitas dwibahasa yang seimbang:
1. **Ekspansi Linguistik Indonesia (`reports/corpus_linguistic_audit.json`)**: Dihasilkan **4.495 frasa unik bahasa Indonesia** (tepat 145 frasa per *intent* di seluruh 31 *intent*, `exact_duplicates = 0`, `cross_intent_collisions = 0`, *normalized Shannon entropy* = `1,0000`) dari ekspansi leksikon kolokial 317+ kosakata.
2. **Sintesis Akustik Terkontrol (`reports/synthetic_acoustic_audit.json`)**: Dihasilkan 8.990 berkas WAV sintetis awal (hingga diperluas menjadi 12.000 klip Indonesia) berformat `16.000 Hz, mono, PCM_16` (`compliance_pct = 100.0%`, `NaN/Inf = 0`, `peak_violations = 0`).
3. **Balanced Bilingual 24K Dataset (`reports/bilingual_dataset_integration_summary.json`)**: Menggabungkan **12.000 klip Indonesia** (6.000 pria, 6.000 wanita) dan **12.000 klip Inggris FSC** (6.238 pria, 5.762 wanita) dengan total **24.000 klip** berdurasi **18,882 jam** (rata-rata `2,832 detik/klip`).

### 3.1.3 Dataset Rekaman Vokal Manusia Nyata (*Acoustic Anchor* — `reports/own_recordings_audit.json`)
Untuk menjembatani domain akustik sintetis ke suara biologis nyata, Haikal merekam **124 klip audio manusia nyata** dalam kondisi ruangan tenang (`data/own_recordings/metadata.csv`), mencakup seluruh 31 *intent* dengan distribusi gaya tutur:
* **31 klip ragam Baku (Formal)**: contoh *"Nyalakan lampu meja"*.
* **31 klip ragam Santai (*Nyantai*)**: contoh *"Nyalain lampu meja dong"*.
* **31 klip ragam Gaul (*Slang*)**: contoh *"Idupin lampu kamar tidur ya"*, *"Stop musiknya sekarang ya"*.
* **31 klip Baseline Single-Take**: variasi pelafalan dasar seluruh 31 intent.

## 3.2 Analisis Dataset

### 3.2.1 Ruang Slot Semantik dan Distribusi Domain
Klasifikasi terdiri atas 3 slot dengan kombinasi valid sebanyak **31 intent kanonikal**:
* **Action (6 kelas)**: `activate`, `bring`, `change language`, `deactivate`, `decrease`, `increase`.
* **Object (14 kelas)**: `Chinese`, `English`, `German`, `Korean`, `heat`, `juice`, `lamp`, `lights`, `music`, `newspaper`, `none`, `shoes`, `socks`, `volume`.
* **Location (4 kelas)**: `bedroom`, `kitchen`, `none`, `washroom`.

Pada korpus Balanced Bilingual 24K, distribusi berdasarkan 5 domain hunian tercatat sebagai berikut:
* *Lighting (Pencahayaan)*: **7.746 klip**
* *Climate (Pengatur Suhu & AC)*: **6.192 klip**
* *System Language (Pengaturan Bahasa)*: **3.870 klip**
* *Robot Butler (Pengantaran Barang)*: **3.096 klip**
* *Media & Audio (Hiburan & Volume)*: **3.096 klip**

### 3.2.2 Audit Delapan Dimensi Zero Data Leakage (`reports/zero_data_leakage_audit.json`)
Korpus 24.000 klip dipartisi secara proporsional **70% Train (16.800) / 15% Valid (3.600) / 15% Test (3.600)** dengan keseimbangan bahasa **1:1** di setiap split (`8.400 ID + 8.400 EN` di Train; `1.800 ID + 1.800 EN` di Valid dan Test). Audit otomatis 8 dimensi mencatat status **GLOBAL PASS**:
1. **Isolasi Kalimat Indonesia (*Strict Unseen Utterance*)**: Total 4.358 frasa unik terbagi menjadi Train `3.065`, Valid `647`, Test `646` dengan **0 irisan kalimat** (`train_test_overlap_count = 0`).
2. **Isolasi Penutur Inggris (*Strict Speaker Disjoint*)**: Total 79 penutur terbagi menjadi Train `53`, Valid `13`, Test `13` dengan **0 irisan penutur** (`train_test_overlap_count = 0`).
3. **Keunikan Binary SHA-256**: 24.000 hash unik terverifikasi dengan **0 duplikat audio** antar split.
4. **Keseimbangan Entropi Kelas**: *Normalized Shannon Entropy* Train `0,999828`, Valid `0,998635`, Test `0,998244`.

## 3.3 Arsitektur Sistem Menyeluruh
Sistem SVARA berjalan dalam arsitektur empat lapis hulu-ke-hilir yang saling terintegrasi:
1. **Lapisan Audio Ingestion & Preprocessing (`src/svara/data/audio.py`)**: Menerima byte audio dari peramban (Web Audio API) atau berkas WAV, menyamakan laju ke 16.000 Hz mono, menjalankan filter Butterworth Bandpass (80–7.500 Hz), normalisasi RMS ke -20,0 dBFS, serta VAD anti-clipping (buffer 250 ms). Fungsi yang sama persis dipakai saat training dan serving (*Rule 7 single source of truth*).
2. **Lapisan Inference Engine & Rejection (`src/svara/serve/inference.py`)**: Memuat `models/svara_hardened_int8.onnx` melalui ONNX Runtime CPU (`intra_op_threads=8` di server FastAPI). Skor probabilitas dihitung per slot dengan *temperature scaling* (`1,2`) dan diagregasi menggunakan **geometric mean**. Jika keyakinan di bawah **ambang batas `0,65`** (`threshold` pada `svara_hardened_int8.meta.json`), perintah berstatus *rejected/abstain* demi keamanan perangkat rumah.
3. **Lapisan Backend Microservice (`src/svara/serve/app.py`)**: API FastAPI yang menangani `/api/health`, `/api/model-info`, `/api/predict`, `/api/devices`, dan `/api/devices/reset` beserta mesin status perangkat rumah pintar (`device_state.py`).
4. **Lapisan Frontend & 3D Digital Twin (`web/`)**: Antarmuka React + TypeScript + Three.js dengan tiga mode visual: **2D Floor Plan**, **3D Home View**, dan **FPP 3D Walkthrough (Game Mode)** lengkap dengan kontrol WASD + Mouse 360° *PointerLock*, Radar MiniMap, serta tombol *Spacebar Push-to-Talk* untuk mengendalikan lampu, lampu tidur, suhu ruangan, dan musik secara langsung.

*Catatan Visualisasi Laporan*: Grafik analisis data eksploratif dan hasil pelatihan yang telah dihasilkan secara otomatis tersimpan pada direktori `reports/figures/`: `eda_audio_spectrogram_examples.png`, `eda_clips_per_speaker.png`, `eda_demographic_distribution.png`, `eda_duration_histogram.png`, `eda_intents_distribution.png`, `eda_slots_distribution.png`, `eda_split_overlap_comparison.png`, dan `training_convergence_curves.png`.

## 3.4 Kebutuhan Hardware
* **Lingkungan Pelatihan (*Training & Optimization*)**:
  * **Perangkat Utama**: Laptop Axioo Pongo (Sistem Operasi Windows 64-bit).
  * **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (`8.188 MiB` / ~8,0 GB VRAM, CUDA `12.4`).
  * **CPU**: `12th Gen Intel(R) Core(TM) i7-12650H`.
  * **RAM & Storage**: RAM `16 GB` (`15,73 GB` terbaca sistem) dan penyimpanan SSD untuk akses dataset `24.000+` berkas audio.
  * **Pelatihan Awan Cadangan**: Google Colab GPU (`notebooks/colab_runner.ipynb`).
* **Lingkungan Inferensi (*Production CPU*)**:
  * Berjalan penuh pada **CPU komputer personal standar** tanpa memerlukan GPU khusus (`CPUExecutionProvider` pada ONNX Runtime) dengan kebutuhan ruang model hanya **90,87 MB**.

## 3.5 Kebutuhan Software
Berdasarkan berkas lingkungan terverifikasi `reports/runs/production_bilingual_w2v2/env.txt` dan konfigurasi proyek:
* **Sistem Operasi**: Microsoft Windows 11 64-bit / Linux.
* **Bahasa & Runtime**: Python 3.13.5 (kompatibel Python 3.10/3.11), Node.js & TypeScript.
* **Pustaka Deep Learning & Inferensi**:
  * PyTorch `2.6.0+cu124` & Torchaudio `2.6.0+cu124`.
  * HuggingFace `transformers` `5.19.0` (model dasar `facebook/wav2vec2-base`).
  * `onnxruntime` `1.30.0`, `onnx`, `soundfile`, `scipy`, `numpy`, `pandas`, `scikit-learn`.
* **Pustaka Web & API**: FastAPI, Uvicorn, Pydantic, React, Vite, Three.js, Tailwind CSS, serta `pytest` (27 berkas pengujian otomatis).

---

# BAB 4. METODOLOGI PENELITIAN

## 4.1 Metodologi Umum
Pengembangan sistem SVARA mengikuti alur kerja eksperimen yang terukur dan dapat direproduksi (*reproducible pipeline*):
1. **Audit Data & Pemisahan Anti-Kebocoran**: Validasi FSC 30.043 klip, pembangunan korpus dwibahasa 24.000 klip, serta audit 8 dimensi *zero leakage*.
2. **Standardisasi Sinyal Akustik**: Penyatuan pipeline preprocessing tunggal di `src/svara/data/audio.py` beserta pengujian paritas format (`reports/phase11_signal_hygiene_parity_audit.json`).
3. **Pelatihan Baseline & Model Bilingual Utama**: Evaluasi perbandingan pemisahan standar (Split A) vs *unseen-utterance* (Split B1), dilanjutkan pelatihan model produksi `production_bilingual_w2v2` pada korpus 24K.
4. **Hardening & Acoustic Anchor Injection (Phase 14)**: Retraining terarah selama 10 *epoch* dengan menggabungkan data sintetis dan 5x *oversampling* 124 rekaman suara asli Haikal di `notebooks/04_hardened_acoustic_anchor_training.ipynb`.
5. **Kompresi Model & Validasi Lapangan**: Ekspor ke ONNX FP32, kuantisasi *Dynamic INT8*, uji paritas numerik terhadap PyTorch, integrasi ke FastAPI + Web 3D, serta uji lapangan nyata 50 kueri.

## 4.2 Preprocessing
Berdasarkan modul `src/svara/data/audio.py` dan audit `reports/phase11_signal_hygiene_parity_audit.json`, setiap audio melewati tahapan identik baik saat *training* maupun *inference*:
1. **Dekode & Resample**: Konversi ke saluran **mono** dan laju sampel **16.000 Hz** dengan batas durasi maksimal **5,0 detik (80.000 sampel)**.
2. **Bandpass Filter**: Filter Butterworth orde-2 (*zero-phase*) pada rentang **80 Hz – 7.500 Hz** untuk meredam dengung listrik/AC di bawah 80 Hz dan desis tinggi di atas 7,5 kHz.
3. **Adaptive RMS Normalization**: Penyetaraan energi ke target **-20,0 dBFS** (`max_gain_db = 30,0 dB`) dengan rumus penguatan:
   $$\text{gain} = \min\left(\frac{10^{-20/20}}{\text{RMS}(x) + \epsilon},\; 10^{30/20}\right)$$
   diikuti *peak limiting* agar amplitudo tidak melampaui $[-1,0, 1,0]$.
4. **Dual-Threshold VAD + Safety Padding**: Pemotongan hening menggunakan ambang mulai `-32,0 dBFS` dan ambang lanjut `-48,0 dBFS`, ditambah **post-speech padding 250 ms (4.000 sampel)** sehingga akhir kata yang diucapkan pelan tidak terpotong. Uji paritas membuktikan selisih antara format array vs byte PCM16 hanya `0,000274`.

## 4.3 Data Augmentation
Untuk meningkatkan ketahanan akustik tanpa merusak struktur fonetik, pipeline SVARA memvalidasi dan mengaplikasikan beberapa teknik augmentasi yang terukur pada `reports/`:
1. **SpecAugment (`reports/specaugment_audit_benchmark.json`)**: *Time masking* (`mask_time_prob = 0,05`, `mask_time_length = 20`) dan *feature channel masking* (`mask_feature_prob = 0,05`, `mask_feature_length = 20`) yang berjalan di dalam lapisan *wav2vec 2.0* selama pelatihan agar model tidak bergantung pada satu segmen frame tunggal.
2. **Simulasi Gema Ruangan / Schroeder Reverb (`reports/schroeder_reverb_benchmark.json`)**: Konvolusi pantulan akustik ruangan nyata (*bedroom* $RT_{60} = 0,28\text{ s}$, *living room* $RT_{60} = 0,48\text{ s}$) tervalidasi bebas `NaN/Inf`.
3. **Perturbasi Kecepatan & Injeksi Noise Mikrofon (`reports/speed_perturbation_benchmark.json`, `reports/laptop_mic_noise_benchmark.json`)**: Variasi tempo bicara `0,92x`, `1,00x`, dan `1,08x` serta pengujian profil kebisingan pada SNR mulai `16 dB`.

## 4.4 Arsitektur Deep Learning
Arsitektur **`Wav2VecSLU`** (`src/svara/models/wav2vec_slu.py`) memiliki total **94.414.007 parameter** (~94,41 juta) dengan struktur berikut:
1. **Feature Encoder (CNN)**: 7 lapisan konvolusi temporal 1D bawaan `facebook/wav2vec2-base` yang **dibekukan seluruhnya** (`freeze_feature_encoder = True`).
2. **Transformer Context Encoder**: **12 lapisan Transformer** dengan dimensi tersembunyi $d = 768$, **12 *attention heads***, dan *intermediate size* `3.072`.
3. **Length-Aware Masked Mean Pooling**: Mengambil vektor keluaran Transformer terakhir $H \in \mathbb{R}^{B \times T' \times 768}$ dan menghitung rata-rata hanya pada frame akustik valid menggunakan *attention mask* agar *zero-padding* tidak mendistorsi representasi:
   $$h_{\text{pool}} = \frac{\sum_{t=1}^{T'} m_t \cdot H_t}{\sum_{t=1}^{T'} m_t}$$
4. **Dropout & Decoupled Slot Heads**: Vektor $h_{\text{pool}}$ melewati lapisan `nn.Dropout(0.1)` lalu bercabang menjadi tiga proyeksi linear terpisah (`nn.ModuleDict`):
   * `heads["action"]`: `nn.Linear(768, 6)`
   * `heads["object"]`: `nn.Linear(768, 14)`
   * `heads["location"]`: `nn.Linear(768, 4)`
   *(Disertai dukungan opsional `joint` head 31 kelas; pada konfigurasi produksi digunakan 3 slot head terpisah dengan bobot loss seimbang).*
5. **Fungsi Kerugian Multi-Tugas (`MultiHeadSLULoss`)**:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(y_{\text{act}}, \hat{y}_{\text{act}}) + \mathcal{L}_{\text{CE}}(y_{\text{obj}}, \hat{y}_{\text{obj}}) + \mathcal{L}_{\text{CE}}(y_{\text{loc}}, \hat{y}_{\text{loc}})$$
   dengan *label smoothing* sebesar `0,05`.

## 4.5 Hyperparameter dan Strategi Optimasi
Berdasarkan konfigurasi produksi `reports/runs/production_bilingual_w2v2/config.yaml` dan `notebooks/04_hardened_acoustic_anchor_training.ipynb`:
* **Optimizer**: Decoupled **AdamW** dengan *weight decay* `0,01`.
* **Differential Learning Rate**:
  * **Transformer Encoder**: `3,0e-5` (laju belajar kecil agar bobot pra-latih `wav2vec2-base` tidak rusak).
  * **Classification Heads**: `1,0e-3` (laju belajar lebih cepat untuk konvergensi proyeksi kelas spesifik rumah pintar).
* **Penjadwalan LR**: *Cosine Annealing Schedule* dengan fase *warm-up* sebesar **10%** (`warmup_ratio = 0,10`) dari total langkah iterasi.
* **Batch & Epochs**: `batch_size = 16`, jumlah pelatihan **10 epochs** (`amp_fp16 = True` menggunakan PyTorch `torch.amp.autocast('cuda')` dan `GradScaler`). Pada eksperimen Split A dan Split B1 awal digunakan batas maksimal `15 epochs` dengan *gradient accumulation steps* = `2`, *gradient clipping norm* = `1,0`, dan *early stopping patience* = `3`.
* **Metrik Evaluasi Utama**: **Exact Match Accuracy**, yakni proporsi sampel uji di mana ketiga slot prediksi ($\hat{y}_{\text{act}}, \hat{y}_{\text{obj}}, \hat{y}_{\text{loc}}$) seluruhnya tepat secara bersamaan.
