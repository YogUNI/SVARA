# Script Presentasi SVARA (19 Slide — Diselaraskan dengan `SVARA_Smart_Voice_Assistant_(2).pdf`)

> **Target Durasi Total:** ~13–15 menit (estimasi ~40–50 detik per slide, plus sesi tanya-jawab/demo terpisah).
> **Gaya Bahasa:** Bahasa Indonesia sehari-hari mahasiswa Teknik Informatika yang sopan ke dosen, mengalir natural (tidak kaku/hafalan), namun tetap tajam di istilah teknis dan jujur berbasis log eksperimen.
> **Pembagian Pembawa Materi (Opsional, bisa disesuaikan):**
> - **Yoga (Y):** Lead ML Engineer, arsitektur `wav2vec 2.0`, eksperimen training, debugging real-world, kuantisasi ONNX INT8, & integrasi sistem.
> - **Haikal (H):** Pembuka/konteks masalah, pengumpulan rekaman suara asli (*anchor dataset*), pengujian lapangan, analisis error, & demo aplikasi 3D.

---

## Catatan Kecil Visual Slide PDF (Supaya Kalian Siap Kalau Dosen Jeli)

Sebelum naik presentasi, perhatikan 3 hal kecil hasil render visual dari NotebookLM di file `SVARA_Smart_Voice_Assistant_(2).pdf`:
1. **Slide 3 (Grafik Batang Overlap):** Ada label angka kecil `5% Tumpang Tindih` pada batang *Data Latih*, padahal teks utamanya benar menyebut **100% tumpang tindih** pada *Data Uji Split A* (248/248 frasa uji pernah muncul di data latih). Di script sudah diluruskan secara natural agar dosen fokus ke poin intinya.
2. **Slide 8 & Slide 14 (Typo Istilah):** Tertulis `"Deviansi"` di banner Slide 8 dan Slide 14—saat bicara cukup ucapkan **"deviasi"**.
3. **Slide 18 (Kotak Kosong Kanan Bawah):** Ada 4 kotak layout tapi hanya 3 yang terisi teks (`ID 3 & 9`, `ID 10`, `ID 18`). Ini aman banget karena memang total hanya ada **4 error dari 50 kueri** (92%), dan dikelompokkan jadi 3 pola akar masalah.

---

## Slide 1 — Judul & Identitas Tim
**Visual di Slide:** `SVARA: Smart Voice Assistant for Residential Automation`, *Pendekatan End-to-End Spoken Language Understanding Bilingual Real-Time*, Yoga Gusti Rachmadi & Muhammad Vicky Haikal — Teknik Informatika, Universitas Mercu Buana, QR Repo `YogUNI/SVARA`, tampilan 3D ruangan smart home dengan radar minimap.  
**Pembicara:** Haikal *(atau Yoga)*

> "Selamat pagi/siang Bapak/Ibu Dosen dan teman-teman semua. Perkenalkan, saya **Muhammad Vicky Haikal**, dan rekan saya **Yoga Gusti Rachmadi** dari Program Studi Teknik Informatika, Universitas Mercu Buana.
>
> Hari ini kami mau mempresentasikan project Deep Learning kami, yaitu **SVARA — Smart Voice Assistant for Residential Automation**. Secara singkat, SVARA ini adalah sistem kendali rumah pintar berbasis suara *real-time* yang bisa paham perintah **dua bahasa sekaligus**—Indonesia dan Inggris—menggunakan pendekatan **End-to-End Spoken Language Understanding (SLU)**, dan langsung kami integrasikan ke simulasi **Digital Twin 3D** seperti yang terlihat di layar.
>
> Semua kode, konfigurasi, sampai catatan eksperimennya sudah kami rapikan dan dokumentasikan terbuka di repositori GitHub kami di `YogUNI/SVARA`."

---

## Slide 2 — Mengapa End-to-End SLU? (Bukan Cascaded ASR + NLU)
**Visual di Slide:** Perbandingan *Arsitektur Cascaded Lama* (`Audio -> ASR -> (Teks Salah) -> NLU -> (Intent Fatal) -> X`, 3 kendala) vs *Arsitektur End-to-End SVARA* (`Audio Mentah -> 3 Slot Intent Simultan -> Action / Object / Location -> ✓`).  
**Pembicara:** Haikal

> "Sebelum masuk ke modelnya, mungkin muncul pertanyaan: *kenapa sih kita nggak pakai cara standar aja—suara diubah jadi teks dulu pakai Speech-to-Text, baru teksnya dipahami sama NLP?*
>
> Di riset dan pengalaman kami di lapangan, arsitektur klasik yang disebut **Cascaded** itu punya tiga penyakit utama. Pertama, ada **error propagation**: begitu modul ASR-nya salah dengar satu kata saja—apalagi kalau aksennya Indonesia atau lagi ada suara kipas angin—kesalahan teks itu langsung bikin NLU di belakangnya salah tebak *intent*-nya secara fatal. Kedua, pas suara diubah ke teks mentah, informasi penting kayak **intonasi dan penekanan suara** itu hilang. Ketiga, kita harus nge-load dua model besar sekaligus di memori, jadi RAM berat dan latensinya numpuk ganda.
>
> Makanya di SVARA, kami pakai arsitektur **End-to-End SLU**. Dari gelombang audio mentah, model langsung memetakan makna perintah ke tiga slot sekaligus—**Action**, **Object**, dan **Location**—tanpa bikin transkrip teks perantara sama sekali."

---

## Slide 3 — Audit Dataset Standar: Jebakan Akurasi Split A
**Visual di Slide:** *Jebakan Akurasi pada Benchmark Standar Dunia*, `30.043 Klip audio di-audit (Dataset FSC)`, `100% Tumpang tindih kalimat uji Split A dengan data latih`, `248 / 248 Frasa uji menghafal`, grafik perbandingan Training vs Split A.  
**Pembicara:** Yoga *(handover halus dari Haikal: "Untuk sisi data dan pemodelannya, lanjut dijelaskan oleh Yoga.")*

> "Terima kasih Kal. Nah, begitu kita mulai ngerjain modelnya, temuan paling menarik justru datang pas kami mengaudit dataset standar dunia yang ditugaskan dari paper Lugosch et al., yaitu **Fluent Speech Commands (FSC)** sebanyak **30.043 klip audio**.
>
> Awalnya kami sempat kaget: kok akurasi di *test set* bawaannya gampang banget tembus hampir 100%? Ternyata pas kami cek dan audit header CSV serta sebaran kalimatnya, di pembagian standar atau **Split A**, seluruh **248 dari 248 frasa uji**—alias **100% kalimat uji Split A**—itu sebenarnya sudah muncul juga di data latih, cuma beda pembicaranya saja.
>
> Artinya, model berisiko cuma **menghafal pola kata**, bukan benar-benar memahami kalimat baru. Belum lagi seluruh 30 ribu klip FSC itu **100% berbahasa Inggris**, sedangkan target demo rumah pintar kita di sini butuh perintah **Bahasa Indonesia** yang natural."

---

## Slide 4 — Mengatasi Kekosongan Dataset SLU Bahasa Indonesia
**Visual di Slide:** `NLP Lexicon -> Microsoft Edge TTS Engine (Ardi, Gadis)` -> `4.495 Frasa unik Indonesia (145 frasa per intent)` & `8.990 Klip audio sintetik bersih (id-ID-ArdiNeural & id-ID-GadisNeural)`.  
**Pembicara:** Yoga

> "Dari masalah itu, kami sadar kita nggak punya dataset SLU *smart home* Bahasa Indonesia yang terstruktur rapi dengan 31 kombinasi intent yang sama kayak FSC. Jadi di fase awal pembangunan dataset Indonesia, kami membuat skrip generator berbasis **NLP Lexicon** untuk merangkai variasi perintah rumah tangga—mulai dari bahasa baku sampai gaya ngomong harian—hingga terkumpul **4.495 frasa unik Bahasa Indonesia**, atau rata-rata **145 variasi frasa untuk setiap intent**.
>
> Terus karena saat itu kami belum punya ratusan pembicara manusia untuk merekam ribuan kalimat itu, langkah awal kami adalah mensintesis seluruh frasa tadi menggunakan **Microsoft Edge Neural TTS** dengan dua karakter suara standar Indonesia: **Ardi** (`id-ID-ArdiNeural`) untuk suara pria dan **Gadis** (`id-ID-GadisNeural`) untuk suara wanita. Dari sini lahirlah **8.990 klip audio sintetik bersih** sebagai fondasi awal korpus Bahasa Indonesia kami."

---

## Slide 5 — Augmentasi Akustik Lingkungan Rumah Nyata
**Visual di Slide:** Waveform di tengah dikelilingi 4 kartu: *Schroeder Reverb (0,28s & 0,48s)*, *Filter Mic (Distorsi mikrofon laptop)*, *Noise Injeksi (SNR 16–26 dB)*, *Perturbasi Speed (0,92x – 1,08x)*. Total: `26.970 Klip Audio Tahan Banting (Robust)`.  
**Pembicara:** Yoga

> "Tapi kami sadar sejak awal: suara TTS itu terlalu bersih, kayak studio kedap suara. Kalau langsung dilatih begitu saja, model bakal kaget begitu kena mic laptop beneran di kamar yang bergema.
>
> Jadi 8.990 klip bersih tadi kami olah lewat pipa augmentasi akustik dengan empat perlakuan: pertama, **Schroeder Reverb** dengan waktu pantul ruang `0,28` dan `0,48` detik biar berasa seperti di ruang tamu atau kamar mandi; kedua, simulasi **Filter Mic** agar karakteristik frekuensinya mirip mikrofon laptop biasa; ketiga, **Injeksi Noise** kipas dan AC rumah dengan SNR `16` sampai `26 dB`; dan keempat, **Perturbasi Speed** di rentang `0,92x` hingga `1,08x` supaya tempo cepat-lambatnya bervariasi.
>
> Hasilnya, korpus Indonesia kami berkembang menjadi **26.970 klip audio** yang jauh lebih realistis."

---

## Slide 6 — Dataset Bilingual Seimbang & Audit Anti-Kebocoran Data
**Visual di Slide:** Donut chart `24.000 Klip (18,882 Jam) Split 70/15/15` (`12.000 ID` / `12.000 EN`), 3 badge `PASSED`: `0 Kebocoran Frasa`, `0 Kebocoran Penutur`, `0 Duplikat Hash (SHA-256)`.  
**Pembicara:** Yoga

> "Untuk melatih model bilingual yang adil dan nggak berat sebelah antara Bahasa Inggris dan Indonesia, kami menyusun dataset terpadu yang benar-benar seimbang: tepat **24.000 klip audio** atau sekitar **18,882 jam rekaman**, terdiri dari **12.000 klip Indonesia** dan **12.000 klip Inggris**, lalu dibagi ketat **70% train, 15% validasi, dan 15% test**.
>
> Dan yang paling kami jaga di sini adalah integritas datanya—jangan sampai skor tinggi karena data bocor. Kami jalankan skrip audit otomatis dan ketiga gerbangnya **PASSED dengan nol kebocoran**: **0 kebocoran frasa** di sisi Indonesia artinya kalimat di *test set* tidak pernah dipakai di *training*; **0 kebocoran penutur** di sisi Inggris; serta **0 duplikat file biner** yang kami verifikasi pakai hash **SHA-256**."

---

## Slide 7 — Arsitektur Model: `wav2vec 2.0` + 3 Decoupled Linear Heads
**Visual di Slide:** `Raw Audio -> Frozen CNN (7 Layers) -> 12-Layer Transformer (12 Attention Heads) -> Masked Mean Pooling -> Action / Object / Location`. Parameter: `facebook/wav2vec2-base`, `94.414.007 Parameter`, `Action (6), Object (14), Location (4)`.  
**Pembicara:** Yoga

> "Masuk ke inti *Deep Learning*-nya, kami memakai backbone **`facebook/wav2vec2-base`** dengan total sekitar **94,4 juta parameter** (`94.414.007` parameter).
>
> Alurnya seperti ini: audio mentah masuk ke **7 layer CNN Feature Encoder** yang kami **freeze**, supaya ekstraksi fitur akustik dasarnya tetap stabil dan tidak rusak saat fine-tuning. Setelah itu, representasi suaranya masuk ke **12 layer Transformer** dengan **12 Attention Heads** untuk menangkap konteks urutan bunyi secara global.
>
> Karena durasi tiap klip beda-beda dan ada padding, kami pakai **Masked Mean Pooling** agar vektor nol hasil padding nggak ikut merusak rata-rata fitur. Baru setelah itu outputnya dipecah ke **tiga kepala klasifikasi paralel yang decoupled**: **Action (6 kelas)**, **Object (14 kelas)**, dan **Location (4 kelas)**."

---

## Slide 8 — Paritas Sinyal: Menjaga Preprocessing Latih & Produksi Identik
**Visual di Slide:** 4 langkah sekuensial: `16 kHz Mono, maks 5,0s (80.000 sampel)` -> `Bandpass Butterworth 80–7.500 Hz` -> `Adaptive RMS -20 dBFS` -> `Dual-Threshold VAD (-32/-48 dBFS + padding 250 ms)`. Banner: `Status Paritas Sinyal Tervalidasi (Deviansi hanya 0,000274)`.  
**Pembicara:** Yoga

> "Salah satu penyebab paling sering model AI bagus di notebook tapi rusak pas jadi web adalah *training-serving skew*—cara audio diproses pas latihan beda sama pas dipakai di website.
>
> Di SVARA, baik saat training maupun di backend web, semuanya wajib lewat satu fungsi pemrosesan tunggal: audio diubah ke **16 kHz Mono** dengan batas maksimal **5 detik atau 80.000 sampel**, lalu masuk filter **Bandpass Butterworth 80 sampai 7.500 Hz** buat buang dengung frekuensi rendah. Setelah itu volumenya diseragamkan dengan **Adaptive RMS ke -20 dBFS**, dan dipotong heningnya pakai **Dual-Threshold VAD** dengan padding **250 milidetik** biar suku kata awal dan akhir nggak kepotong.
>
> Ketika kami uji paritas sinyalnya antara pipeline latih dan server backend, **deviasi numeriknya cuma 0,000274**—jadi praktis identik."

---

## Slide 9 — Hasil Pelatihan Bilingual & Konvergensi Model
**Visual di Slide:** Grafik Loss vs Accuracy (Epoch 1–10), marker *Best Epoch ke-7*, 3 kartu skor: `99,50% Unseen ID Test (1.800 klip)`, `98,83% FSC EN Test (1.800 klip)`, `99,14% Combined Bilingual (3.600 klip)`.  
**Pembicara:** Yoga

> "Saat kami latih model bilingual ini selama 10 epoch, konvergensinya berjalan mulus dan stabil—titik terbaiknya dicapai di **Epoch ke-7**.
>
> Pas kita uji di *test set* tertutup sebanyak **3.600 klip audio**, hasilnya sangat menjanjikan di atas kertas: pada **1.800 klip Unseen Bahasa Indonesia**, akurasi exact-match-nya menyentuh **99,50%**; di **1.800 klip Bahasa Inggris FSC**, tembus **98,83%**; dan rata-rata gabungannya **99,14%**.
>
> Tapi di titik ini kami nggak langsung puas, karena kami ingin membuktikan dulu apakah model ini beneran paham kalimat baru atau cuma pintar di kondisi laboratorium."

---

## Slide 10 — Bukti Anti-Hafalan pada Split Ketat (Split B1)
**Visual di Slide:** Tabel evaluasi FSC: *Kondisi Acak (0-Epoch)* `0,83%`, *Uji Split A (Tumpang Tindih)* `99,60%`, *Uji Ketat Split B1 (5.670 Klip Baru)* `95,87%`. Kesimpulan: `wav2vec 2.0 terbukti murni kebal hafalan pada kalimat yang 100% belum pernah dilihat.`  
**Pembicara:** Yoga

> "Untuk menguji itu, kami jalankan eksperimen pembanding di dataset FSC. Kalau modelnya masih kosong alias *0-epoch*, akurasi tebak acaknya memang cuma **0,83%**. Di Split A yang kalimatnya tumpang tindih tadi, model mencapai **99,60%**.
>
> Nah, ujian sesungguhnya ada di **Split B1**, yaitu **5.670 klip uji dengan kalimat yang 100% belum pernah dilihat model selama training**. Hasilnya, akurasi memang turun wajar sekitar 3,7 poin menjadi **95,87%**—dan buat kami angka **95,87% di unseen utterance** itu justru bukti kuat bahwa representasi *wav2vec 2.0* ini beneran menangkap semantik perintahnya, bukan sekadar menghafal."

---

## Slide 11 — Realita Uji Lapangan Awal (6 November): Anjlok ke 78%!
**Visual di Slide:** Segitiga warning, *Bug Frontend: Audio terpotong prematur di 3,5 detik*, *Prosody Trap: Model menuntut intonasi datar/robotik ala TTS Ardi/Gadis*. Banner: `Akurasi uji lapangan awal (6 Nov) anjlok drastis tertahan di 78,00%.`  
**Pembicara:** Haikal *(handover dari Yoga: "Nah, tapi cerita serunya pas kita bawa ke dunia nyata—ini Haikal yang ngerasain langsung pas nguji.")*

> "Betul banget Pak/Bu, di notebook angkanya 99%, tapi begitu kami colok mic dan uji live pertama kali tanggal **6 November**, akurasinya langsung **anjlok ke 78,00%**! Di sinilah kami sadar kalau skor tinggi di dataset sintetik belum tentu aman di suara manusia asli.
>
> Setelah kami bongkar bareng-bareng, ternyata ada dua biang keroknya. Pertama ada **bug di sisi frontend** yang diam-diam memotong durasi rekaman di **3,5 detik**, padahal backend siap sampai **5 detik**—jadi kalimat yang agak panjang langsung kepotong ujungnya. Kedua, dan ini pelajaran paling mahal buat kami, kami kena **Synthetic Prosody Trap**: karena 100% data Indonesia awalnya pakai suara TTS Ardi dan Gadis, model jadi 'manja' dan menuntut nada bicara yang datar-stabil ala TTS. Begitu saya ngomong pakai intonasi manusia biasa yang agak santai atau naik-turun, modelnya langsung bingung."

---

## Slide 12 — Rekayasa Perbaikan 3 Lapisan (Hardware, Pitch, & SpecAugment)
**Visual di Slide:** `Solusi Rekayasa Bertahap`: `Fix Hardware Buffer (3,5s -> 5,0s)` -> `GPU Pitch Shifting (8.990 TTS ke 10 profil nada manusia 101–262 Hz, total 8,311 jam)` -> `SpecAugment (Penyamaran waktu & frekuensi)`.  
**Pembicara:** Yoga

> "Dari temuan 78% itu, kami langsung eksekusi tiga perbaikan terarah.
>
> Pertama, kami perbaiki **Hardware Buffer di frontend** supaya batas rekamannya sejajar penuh di **5,0 detik**. Kedua, untuk mematahkan *Prosody Trap* suara TTS Ardi dan Gadis, kami bikin skrip **GPU Pitch Shifting** yang menggeser seluruh **8.990 klip TTS** tadi ke **10 profil rentang nada vokal manusia** antara **101 sampai 262 Hz**—menghasilkan sekitar **8,311 jam** variasi pitch supaya model nggak bergantung pada dua frekuensi TTS saja. Ketiga, kami aktifkan **SpecAugment** di arsitektur *wav2vec 2.0* yang menyamarkan sebagian blok waktu dan frekuensi saat latihan, memaksa model belajar konteks kalimatnya secara utuh."

---

## Slide 13 — Kalibrasi Domain dengan Rekaman Suara Asli Manusia (Acoustic Anchor)
**Visual di Slide:** Suara manusia -> `x5 Oversampling` -> `GPU RTX 4060`. `124 rekaman suara asli (Baku, Nyantai, Slang)`, `5x Oversampling = 620 klip anchor + 2.170 sintetis`, `10 epoch AMP FP16 (Loss: 4,7569 -> 4,2130)`. Callout: `100,00% Akurasi Validasi = Kalibrasi Domain Anchor, BUKAN klaim unseen generalization.`  
**Pembicara:** Yoga *(atau Haikal jelasin rekaman, Yoga jelasin training-nya)*

> "Selain mengacak pitch sintetik, kami juga memasukkan jangkar suara manusia beneran. Haikal merekam langsung **124 klip suara asli** dengan tiga gaya bicara: bahasa baku, gaya nyantai sehari-hari, sampai bahasa slang.
>
> Supaya 124 klip suara manusia ini nggak tenggelam dibanding ribuan klip sintetik, di tahap *hardened acoustic anchor training* kami terapkan **5x oversampling** menjadi **620 klip anchor**, lalu kami campur dengan **2.170 klip sintetik** (total 2.790 klip per epoch) dan kami latih ulang selama **10 epoch** memakai presisi campuran **AMP FP16 di GPU RTX 4060**. Loss-nya turun konsisten dari **4,7569 ke 4,2130**.
>
> Dan perlu kami tekankan sejujur mungkin di sini: angka **100,00% di validasi** pada slide ini adalah **Kalibrasi Domain Anchor** di 124 klip tersebut untuk mengunci karakteristik suara manusia di ruang model, **bukan** kami klaim sebagai skor generalisasi data baru—pengujian sesungguhnya tetap kami ukur lewat uji live baru di lapangan setelah ini."

---

## Slide 14 — Kompresi Produksi: Kuantisasi ONNX INT8 & Confidence Gate
**Visual di Slide:** Timbangan `360,34 MB (PyTorch FP32)` vs `90,87 MB (ONNX INT8)`, `3,97x Rasio Kompresi`, `0,000001 Maksimal deviansi numerik (PASSED)`, `0,65 Reject Threshold (Geometric mean, Temp 1,2)`, *Live Tester Note: Kecepatan mean 1,72 detik pada 3 kueri slang dengan keyakinan >95,9%*.  
**Pembicara:** Yoga

> "Setelah modelnya matang, tantangannya sekarang pindah ke deployment: model PyTorch FP32 bawaan ukurannya **360,34 MB**, lumayan berat kalau harus jalan di CPU laptop biasa tanpa GPU.
>
> Jadi kami ekspor dan kuantisasi secara dinamis ke **ONNX INT8**, dan ukurannya langsung menyusut hampir empat kali lipat—tepatnya **3,97x lebih kecil** menjadi hanya **90,87 MB**! Saat kami verifikasi dengan test uji kesesuaian, **deviasi numeriknya maksimal cuma 0,000001** (status **PASSED**), jadi akurasinya praktis tidak rusak gara-gara kompresi.
>
> Kami juga pasang **Reject Threshold di angka 0,65** memakai *geometric mean* probabilitas ketiga slot dengan kalibrasi suhu `1,2`, supaya kalau user cuma batuk atau ngomong nggak jelas, rumah pintarnya nggak asal mengeksekusi perintah. Pada uji cepat *live tester* dengan 3 kueri slang, sistem merespons rata-rata **1,72 detik** dengan tingkat keyakinan di atas **95,9%**."

---

## Slide 15 — Integrasi Full-Stack: FastAPI + Digital Twin 3D Interaktif
**Visual di Slide:** `Microservice: Inferensi ONNX INT8 murni di CPU (FastAPI)`, `Frontend 3D: React + Three.js Digital Twin`, `Navigasi WASD + Spacebar Push-to-Talk`. Screenshot aplikasi web 3D ruangan smart home + crosshair & minimap.  
**Pembicara:** Haikal

> "Biar sistem AI-nya nggak cuma mentok di terminal, kami bungkus menjadi aplikasi web interaktif penuh. Di sisi backend, **FastAPI** melayani inferensi **ONNX INT8 murni di CPU**—jadi ringan dan nggak butuh GPU server mahal.
>
> Di sisi frontend, kami bangun simulasi **Digital Twin 3D** menggunakan **React dan Three.js**. Pengguna bisa jalan-jalan di dalam model rumah 3D pakai tombol **WASD**, arahkan pandangan kamera, dan cukup tahan **Spacebar** sebagai *Push-to-Talk* untuk memberi perintah suara langsung—nanti lampu, AC/pemanas, atau pemutar musik di ruangan 3D-nya langsung bereaksi *real-time*."

---

## Slide 16 — Hasil Uji Lapangan Final (7 November): Lonjakan +14% ke 92,00%!
**Visual di Slide:** `Hasil Uji 7 Nov, 50 Kueri Live`, panah besar `+14%`, `92,00% Exact Match (46/50 Kueri Tepat)`, `100% Acceptance Rate & Slot Action Tepat (50/50)`, `3.070,71 ms Mean Latency CPU (RTF 1,2283)`.  
**Pembicara:** Haikal

> "Sekarang kita lihat pembuktian akhirnya! Pada tanggal **7 November**, kami lakukan **50 kueri live** langsung lewat mikrofon secara *end-to-end* setelah semua perbaikan tadi digabungkan.
>
> Hasilnya langsung melonjak **+14%**, dari yang awalnya 78% di tanggal 6 November naik menjadi **92,00% Exact Match**—artinya **46 dari 50 kalimat perintah** tepat ketiga-tiga slotnya sekaligus! Bahkan untuk **Acceptance Rate** dan khusus slot **Action**-nya, akurasinya **100% tepat di 50 dari 50 kueri**. Dari sisi kecepatan di CPU murni, rata-rata waktu prosesnya sekitar **3 detik** (`3.070,71 ms`, dengan Real-Time Factor `1,2283`)."

---

## Slide 17 — Rincian Kekuatan Model di Berbagai Gaya Tutur & Domain
**Visual di Slide:** *Gaya Tutur Nyata*: `Colloquial / Slang: 14/14 (100%)`. *Dominasi Domain Mutlak 100%*: `Media (10/10)`, `Appliances (10/10)`, `System (10/10)`. *Tantangan Tersisa*: `Climate (90%)`, `Lighting (70%)`.  
**Pembicara:** Haikal

> "Kalau kita bedah lebih dalam isi 50 kueri uji tadi, ada temuan yang bikin kami cukup bangga: di kategori **bahasa gaul atau slang sehari-hari**, model kami mencetak **14 dari 14 tepat (100%)**! Jadi ungkapan santai seperti *'gerah banget nih'* atau *'matiin dong lagunya'* sudah berhasil dipahami model tanpa perlu bahasa kaku.
>
> Per kategori perangkat pun **Media**, **Appliances**, dan **System** tembus **100% (masing-masing 10/10)**. Sementara sisa errornya terkonsentrasi di **Climate (90%)** dan **Lighting (70%)**."

---

## Slide 18 — Analisis Jujur 4 Kesalahan yang Tersisa (Error Analysis)
**Visual di Slide:** 3 kartu error terisi (dari 4 grid layout): `ID 3 & 9: Kueri 'seluruh lampu' tertukar menjadi objek music`, `ID 10: Ambiguitas objek spesifik lamp vs lights umum`, `ID 18: Frasa 'seluruh ruangan' salah atribut ke lokasi washroom`. Kesimpulan: `penguatan semantik untuk kueri berbasis lokasi universal (location: none)`.  
**Pembicara:** Haikal *(atau Yoga)*

> "Supaya evaluasinya objektif, kami juga bedah tuntas **4 kueri yang meleset** tadi, yang sebenarnya mengerucut ke **3 pola akar masalah** (itu sebabnya ada tiga kotak terisi di layar):
>
> Pertama di **ID 3 dan 9**, kueri yang mengandung frasa **'seluruh lampu'** tertukar ke objek *music*—ini terjadi karena kata-kata pengubah jamak/universal belum cukup kuat distribusinya dibanding korpus musik. Kedua di **ID 10**, ada **ambiguitas antara label `lamp` (lampu meja/spesifik) dan `lights` (lampu ruangan umum)** di struktur label FSC bawaan. Dan ketiga di **ID 18**, frasa **'seluruh ruangan'** justru salah masuk ke lokasi *washroom* alih-alih `none`.
>
> Jadi kesimpulannya jelas: model ini sudah kebal slang, tapi masih butuh **penguatan semantik pada kata-kata lokasi universal (`location: none`)** serta pemisahan konteks `lamp` vs `lights`."

---

## Slide 19 — Penutup & Roadmap Pengembangan Selanjutnya
**Visual di Slide:** 3 langkah roadmap: `Langkah 1: Tercapai (Hari Ini)` — Model CPU <100MB, E2E Real-time, Akurasi Lapangan 92%; `Langkah 2: Fase Lanjut 1` — On-Device Wake-Word (ganti push-to-talk); `Langkah 3: Fase Lanjut 2` — Deployment mandiri ke Edge Computing / Raspberry Pi.  
**Pembicara:** Yoga *(penutup)*

> "Sebagai penutup, posisi SVARA hari ini di **Langkah 1** sudah tercapai utuh: kami berhasil membawa model Transformer SLU menjadi **under 100 MB di CPU**, berjalan *end-to-end real-time* di dalam simulasi rumah 3D, dengan akurasi uji lapangan **92%**.
>
> Ke depannya kalau proyek ini dilanjutkan, arah pengembangannya ada dua tahap yang sudah jelas: **Fase Lanjut 1** adalah menambahkan deteksi **On-Device Wake-Word**—misalnya cukup panggil *'Hai SVARA'* tanpa perlu pencet Spacebar lagi—dan **Fase Lanjut 2** adalah membawa model ONNX INT8 yang ringan ini langsung ke perangkat **Edge Computing seperti Raspberry Pi** supaya benar-benar bisa dipasang mandiri di rumah nyata.
>
> Sekian presentasi dari kami berdua. Kalau Bapak/Ibu Dosen berkenan, setelah ini kami siap lanjut ke demo langsung aplikasi 3D-nya atau sesi tanya jawab. Terima kasih banyak atas perhatiannya!"

---

## Bank Jawaban Singkat Kalau Dosen Bertanya (Jujur & Berbasis Data)

- **Q: Kenapa di Slide 13 akurasinya 100%, bukannya overfitting?**  
  **A:** "Betul Pak/Bu, kami justru sengaja memberi catatan tegas di Slide 13 bahwa 100% di situ adalah akurasi kalibrasi pada 124 rekaman anchor yang memang di-*oversample* 5 kali agar model mengenal karakter vokal manusia asli. Ujian generalisasi sesungguhnya bukan angka 100% itu, melainkan **50 kueri live baru di Slide 16 yang hasilnya 92,00%**."
- **Q: Kenapa latensi CPU masih 3,07 detik (`RTF 1,2283`), apakah masih bisa lebih cepat?**  
  **A:** "Angka `3.070 ms` di Slide 16 sudah termasuk seluruh overhead pengiriman audio & pemrosesan 50 kueri di CPU; sedangkan inferensi murni di *live tester* 3 kueri tercatat rata-rata **1,72 detik**. Untuk menurunkannya lagi ke sub-detik, langkah berikutnya adalah memangkas *max padding* dinamis (tidak memproses buffer 5 detik penuh jika VAD hanya mendeteksi 1,5 detik suara) atau memakai varian backbone yang lebih kecil seperti `wav2vec2` hasil *layer pruning*/distilasi."
- **Q: Kenapa masih campur Inggris dan Indonesia labelnya (`action`, `object`, `location` berbahasa Inggris)?**  
  **A:** "Karena skema 31 intent SVARA mengikuti taksonomi baku **Fluent Speech Commands (Lugosch et al., 2019)** (`action`, `object`, `location` seperti `activate`, `lights`, `kitchen`) supaya arsitektur bilingual-nya bisa berbagi satu *head* klasifikasi yang konsisten baik input suaranya Bahasa Indonesia maupun Bahasa Inggris."
