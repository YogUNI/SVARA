# PROMPT KHUSUS NOTEBOOKLM — PEMBUATAN SLIDE PRESENTASI SVARA (19 SLIDE: CLEAN & VISUAL-FIRST)

Salin seluruh prompt di dalam kotak di bawah ini ke kolom instruksi (*Custom Prompt*) saat membuat **Slide Deck / Presentation Outline** di **NotebookLM** setelah kamu mengunggah 3 file sumber berikut (ditambah file grafik `.png` dari folder `reports/figures/`):
1. `MATERI_PRESENTASI_NOTEBOOKLM_SVARA.md`
2. `LAPORAN_SVARA_BAGIAN_1_BAB_1_SD_4.md`
3. `LAPORAN_SVARA_BAGIAN_2_BAB_5_SD_8_DAN_LAMPIRAN.md`

---

```markdown
Buatkan materi dan desain struktur Slide Presentasi yang komprehensif sebanyak **19 Slide** untuk presentasi Tugas Besar Deep Learning mahasiswa Teknik Informatika Universitas Mercu Buana berjudul "SVARA: Smart Voice Assistant for Residential Automation" (Tim: Yoga Gusti Rachmadi & Haikal).

Kenapa 19 Slide? Agar setiap slide HANYA membahas 1 gagasan utama dengan tampilan sangat bersih (clean), lega, tidak padat teks, dan memaksimalkan grafik/diagram visual di hampir setiap slide.

ATURAN MUTLAK DESAIN, STRUKTUR, DAN KEJUJURAN DATA:

1. Tampilan Clean, Modern, & Visual-First (1 Ide = 1 Slide, Anti Wall-of-Text):
   - Setiap slide maksimal 3–4 poin pendek (8–12 kata per poin) atau 1 tabel/grafik fokus utama. Minimal 35–40% ruang kosong (*whitespace*).
   - Sertakan komponen visual spesifik di setiap slide: diagram alur, KPI cards angka besar, grafik batang/garis, atau slot penempatan grafik asli dari `reports/figures/*.png` dan screenshot Web 3D Smart Home.
   - Palet warna elegan, bersih, kontras tinggi (misal latar putih/abu terang bersih atau dark slate profesional dengan maksimal 2 warna aksen konsisten).

2. 100% Akurat & Jujur Berdasarkan Data Eksperimen Nyata (Zero Exaggeration / Zero Fabrication):
   - Gunakan HANYA data terverifikasi dari dokumen sumber:
     * Audit FSC: 30.043 klip, 100% kalimat uji Split A tumpang tindih dengan training (248/248 frasa).
     * Mengatasi Ketiadaan Dataset Indonesia: Ekspansi leksikon -> 4.495 frasa unik (145 frasa/intent) -> sintesis Microsoft Edge Neural TTS (`id-ID-ArdiNeural` & `id-ID-GadisNeural`) menghasilkan 8.990 klip bersih -> augmentasi lingkungan nyata (Schroeder Reverb `0,28s/0,48s`, mic laptop, noise `SNR 16–26 dB`, speed `0,92x–1,08x`) = 26.970 klip audio (25,039 jam).
     * Korpus Final Balanced Bilingual 24K: 24.000 klip (12.000 ID + 12.000 EN, 18,882 jam), 31 intent, split 70/15/15 (16.800 / 3.600 / 3.600), lolos 8 dimensi Zero Data Leakage (0 overlap frasa ID & 0 overlap penutur EN, 0 duplikat hash).
     * Arsitektur: `facebook/wav2vec2-base` (94.414.007 parameter, 7 CNN layers frozen + 12 Transformer layers, 12 attention heads, hidden 768) + Masked Mean Pooling + 3 linear slot head terpisah (`Action` 6, `Object` 14, `Location` 4).
     * Signal Hygiene: 16 kHz mono, maks 5,0s (80.000 sampel), Butterworth Bandpass 80–7500 Hz, Adaptive RMS -20 dBFS, Dual-Threshold VAD (-32/-48 dBFS) + padding 250 ms (`single source of truth`, parity diff `0,000274`).
     * Evolusi Akurasi Indonesia -> Bilingual: Awal 81,94% (155 klip) -> Robust 92,26% -> Bilingual 24K (`production_bilingual_w2v2`, best epoch 7 Val 98,69%): Unseen ID Test 99,50% (1.800 klip), FSC EN Test 98,83% (1.800 klip), Combined 99,14% (3.600 klip).
     * Uji Generalisasi Ketat FSC: 0-epoch acak 0,83%, Split A standar 99,60%, Split B1 Unseen-Utterance 95,87% (5.670 klip).
     * Benturan Dunia Nyata (*Synthetic Prosody Trap*): Model TTS Ardi/Gadis kaku saat diuji suara manusia santai + bug audio frontend terpotong di 3,5s -> Uji lapangan 50 kueri sebelum hardening (6 Nov) baru mencapai 78,00% (39/50 tepat, Appliances 60%).
     * Solusi Phase 11–14: Fix buffer 5,0s + GPU Pitch Shift 8.990 klip TTS ke 10 profil nada (101–262 Hz, 8,311 jam) + SpecAugment + Injeksi 124 rekaman suara asli Haikal (Baku/Nyantai/Slang, 5x oversampling = 620 anchor + 2.170 sintetis) dilatih 10 epoch di RTX 4060 AMP FP16 (Train Loss `4,7569 -> 4,2130`, Val Loss `0,8038 -> 0,7546`, kalibrasi anchor `100,00%` — jelaskan secara jujur ini kalibrasi domain anchor, bukan klaim unseen!).
     * Kompresi ONNX INT8: 360,34 MB (FP32) -> 90,87 MB (INT8, kompresi 3,97x), deviasi numerik maks 0,000001 (PASSED), threshold reject 0,65 (geometric mean, temp 1,2). Live tester 3 klip slang/nyantai: 95,9%–96,2% confidence (mean 1,72 detik).
     * Real-World Field Test Final (7 Nov, 50 kueri live): Naik +14% menjadi 46/50 Exact Match = 92,00% (Action 100% tepat 50/50), Acceptance Rate 100%, Mean Latency 3.070,71 ms, RTF 1,2283. Breakdown domain: Media 100%, Appliances 100%, System 100%, Climate 90%, Lighting 70%; Gaya tutur `colloquial` 14/14 (100%). Analisis jujur 4 kasus salah (ID 3, 9, 10, 18).

3. Peta Susunan 19 Slide Wajib (Dengan Pembagian Visual & Pembicara Yoga/Haikal):
   - Slide 1: Sampul — SVARA Smart Home Voice Assistant (Tim Yoga & Haikal, Teknik Informatika UMB, GitHub Repo).
   - Slide 2: Latar Belakang & Masalah — Keterbatasan Kontrol Sentuh & Kegagalan Domino *Cascaded* (ASR -> NLU) vs *End-to-End SLU* [Visual: Diagram Perbandingan 2 Alur].
   - Slide 3: Audit Benchmark Standar (FSC Inggris) — Jebakan 100% Tumpang Tindih Kalimat Uji [Visual: `eda_split_overlap_comparison.png`].
   - Slide 4: Tantangan Bahasa & Strategi Awal Neural TTS — Mencari Dataset Indonesia -> Bangun Sendiri Pakai `Microsoft Edge TTS` (`Ardi` & `Gadis`, 4.495 Frasa Unik) [Visual: Diagram NLP Lexicon -> Neural TTS].
   - Slide 5: Ekspansi & Simulasi Lingkungan Nyata (26.970 Klip) — Schroeder Reverb, Filter Mic Laptop, Noise Kipas/AC, Speed Perturbation [Visual: 4 Kartu Efek Akustik].
   - Slide 6: Korpus Balanced Bilingual 24K & Audit 8 Dimensi *Zero Data Leakage* [Visual: `eda_intents_distribution.png` & `eda_slots_distribution.png` + KPI 0 Overlap].
   - Slide 7: Demografi Penutur & Distribusi Durasi Audio (Dasar Cutoff 5,0 Detik) [Visual: `eda_demographic_distribution.png` & `eda_duration_histogram.png`].
   - Slide 8: Arsitektur Inti `Wav2VecSLU` Multi-Head Classifier (94,41M Param, CNN Frozen + 12 Transformer + 3 Slot Heads) [Visual: Diagram Blok Arsitektur Jaringan].
   - Slide 9: Signal Hygiene & Training-Serving Parity (`src/svara/data/audio.py`: Bandpass 80–7500 Hz, RMS -20 dBFS, VAD -48 dBFS + Buffer 250ms) [Visual: Alur Pipeline Preprocessing Tunggal].
   - Slide 10: Pembuktian Generalisasi FSC: 0-Epoch (0,83%) vs Split A (99,60%) vs Split B1 Unseen-Utterance (95,87%) [Visual: Bar Chart Komparasi + Makna Selisih 3,73%].
   - Slide 11: Evolusi Akurasi Indonesia $\rightarrow$ Bilingual 24K (81,94% -> 92,26% -> 99,50% Unseen ID / 98,83% EN / 99,14% Combined) [Visual: Grafik Tangga Kenaikan Model].
   - Slide 12: Benturan Dunia Nyata: *"The Synthetic Prosody Trap"* — Kenapa Model TTS Kaku di Mic & Uji Lapangan Awal Tertahan di 78% [Visual: Perbandingan Gelombang Datar TTS vs Dinamis Manusia + Bug Cap 3,5s].
   - Slide 13: Rekayasa Solusi Phase 11–13: Perbaikan Buffer 5,0s, GPU Pitch Shift 8.990 Klip (101–262 Hz), & SpecAugment [Visual: Distribusi 10 Profil Pitch GPU RTX 4060].
   - Slide 14: Phase 14 Acoustic Anchor Injection: 124 Rekaman Suara Asli Haikal (Baku/Nyantai/Slang) & Training 10 Epoch [Visual: `eda_audio_spectrogram_examples.png` & `training_convergence_curves.png` + Catatan Jujur Kalibrasi 100%].
   - Slide 15: Optimasi Produksi: Ekspor Universal ONNX FP32 -> Dynamic INT8 Quantization (360,34 MB -> 90,87 MB, Kompresi 3,97x, Parity `0,000001`) [Visual: KPI Card Kompresi & Ambang Reject 0,65].
   - Slide 16: Hasil Uji Lapangan Nyata 50 Kueri: Lonjakan 78% -> 92% (Domain & Gaya Tutur) [Visual: Grouped Bar Chart Sebelum vs Sesudah + 14/14 Colloquial 100%].
   - Slide 17: Error Analysis Jujur: Membedah 4 Kasus Salah (ID 3, 9, 10, 18) & Evaluasi Kritis [Visual: Tabel 4 Kasus Error + Insight Perbaikan `lamp` vs `lights`].
   - Slide 18: Implementasi Sistem Web Full-Stack & Live Demo 3D Smart Home Walkthrough (FastAPI + React/Three.js + Spacebar Push-to-Talk) [Visual: Arsitektur Deployment + Slot Screenshot 2D/3D/FPP].
   - Slide 19: Kesimpulan Kuantitatif, Keterbatasan Jujur, & Rencana Pengembangan (Wake-Word, Bahasa Daerah, Edge SBC) + Sesi Tanya Jawab.

Untuk setiap slide, tuliskan format output sebagai:
- **Slide [Nomor]: [Judul Slide]** *(Pembicara: Yoga / Haikal)*
- **Isi Teks di Slide** (super ringkas, bullet maksimal 12 kata)
- **Visual / Gambar / Diagram yang Dipasang** (jelaskan layout visual dan file `.png` spesifik dari `reports/figures/` atau diagram/screenshot apa yang diletakkan)
- **Catatan Pembicara (Speaker Notes)** (skrip presentasi alami dalam Bahasa Indonesia yang siap diucapkan di depan dosen).
```
