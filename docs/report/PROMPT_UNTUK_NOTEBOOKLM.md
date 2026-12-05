# PROMPT KHUSUS NOTEBOOKLM — PEMBUATAN SLIDE PRESENTASI SVARA (CLEAN & VISUAL-FIRST)

Salin seluruh prompt di dalam kotak di bawah ini ke kolom instruksi (*Custom Prompt*) saat membuat **Slide Deck / Presentation Outline** di **NotebookLM** setelah kamu mengunggah 3 file sumber berikut (dan opsional: gambar-gambar di folder `reports/figures/`):
1. `MATERI_PRESENTASI_NOTEBOOKLM_SVARA.md`
2. `LAPORAN_SVARA_BAGIAN_1_BAB_1_SD_4.md`
3. `LAPORAN_SVARA_BAGIAN_2_BAB_5_SD_8_DAN_LAMPIRAN.md`

---

```markdown
Buatkan materi dan desain struktur Slide Presentasi (12 Slide) untuk presentasi Tugas Besar Deep Learning mahasiswa Teknik Informatika Universitas Mercu Buana berjudul "SVARA: Smart Voice Assistant for Residential Automation" (Tim: Yoga Gusti Rachmadi & Haikal).

ATURAN MUTLAK DESAIN, STRUKTUR, DAN KEJUJURAN DATA:

1. Tampilan Clean, Modern, & Visual-First (Anti Teks Penuh / Wall-of-Text):
   - Setiap slide HARUS bersih, lega (minimal 35% whitespace), maksimal 3–4 poin ringkas per slide (maksimal 10–12 kata per poin) atau 1 tabel perbandingan/grafik utama yang jelas.
   - Prioritaskan VISUAL di hampir setiap slide! Sertakan deskripsi komponen visual spesifik (diagram alur, bagan perbandingan, callout angka metrik besar/KPI cards, dan slot penempatan gambar grafik asli dari `reports/figures/*.png` serta screenshot Web 3D Smart Home).
   - Gunakan palet warna profesional yang konsisten dan nyaman dipandang di proyektor (latar belakang terang/bersih atau slate gelap elegan dengan kontras teks tajam dan maksimal 2 warna aksen).

2. 100% Akurat & Jujur Berdasarkan Data Eksperimen Nyata (Zero Exaggeration / Zero Fabrication):
   - DILARANG mengarang angka atau membesar-besarkan hasil menjadi "hampir 100% semua" tanpa konteks yang jujur. Gunakan HANYA data terverifikasi dari dokumen sumber:
     * Audit FSC: 30.043 klip, tapi 100% kalimat uji Split A tumpang tindih dengan training (248/248 frasa).
     * Korpus Bilingual 24K: 24.000 klip (12.000 ID + 12.000 EN, 18,882 jam), 31 intent, split 70/15/15 (16.800 / 3.600 / 3.600), lolos 8 dimensi Zero Data Leakage (0 overlap frasa ID & 0 overlap penutur EN).
     * Arsitektur: `facebook/wav2vec2-base` (94.414.007 parameter, CNN frozen + 12 Transformer layers) + Masked Mean Pooling + 3 slot head terpisah (`Action` 6, `Object` 14, `Location` 4).
     * Evolusi Indonesia -> Bilingual: Awal 81,94% (155 klip) -> Robust 92,26% -> Bilingual 24K (`production_bilingual_w2v2`, best epoch 7 Val 98,69%): Unseen ID Test 99,50% (1.800 klip), FSC EN Test 98,83% (1.800 klip), Combined 99,14% (3.600 klip).
     * Uji Generalisasi Ketat FSC: 0-epoch acak 0,83%, Split A standar 99,60%, Split B1 Unseen-Utterance 95,87% (5.670 klip).
     * Phase 14 Acoustic Anchor Retraining (RTX 4060, AMP FP16, 10 Epoch): 2.170 sintetis + 5x oversampling 124 rekaman suara Haikal (Baku/Nyantai/Slang). Train Loss 4,7569 -> 4,2130; Val Loss 0,8038 -> 0,7546; Kalibrasi Anchor 100,00% — WAJIB tulis secara jujur bahwa 100% ini adalah kalibrasi domain anchor (karena 124 klip ikut diinjeksi 5x saat latih), BUKAN klaim unseen!
     * Kompresi ONNX INT8: 360,34 MB (FP32) -> 90,87 MB (INT8, kompresi 3,97x), deviasi numerik maks 0,000001 (PASSED), threshold reject 0,65 (geometric mean, temp 1,2). Live tester 3 klip slang/nyantai: 95,9%–96,2% confidence (mean 1,72 detik).
     * Real-World Field Test (50 kueri live): 46/50 Exact Match = 92,00% (Action 100% tepat 50/50), Acceptance Rate 100%, Mean Latency 3.070,71 ms, RTF 1,2283. Breakdown: Media 100%, Appliances 100%, System 100%, Climate 90%, Lighting 70%, lengkap dengan analisis jujur 4 kasus salah (ID 3, 9, 10, 18 pada frasa universal "semua/seluruh" & batas halus `lamp` vs `lights`).

3. Susunan 12 Slide Wajib (Bilingual/Indonesia Akademis Ringkas):
   - Slide 1: Sampul (Judul, Tim Yoga & Haikal, UMB, Link GitHub).
   - Slide 2: Masalah Nyata & Alur Perjalanan SVARA (FSC Inggris -> Neural TTS -> Suara Asli Haikal) [Visual: Timeline Evolusi 5 Babak + Cascaded vs End-to-End].
   - Slide 3: Audit FSC & Strategi Awal Neural TTS (4.495 Frasa -> 26.970 Klip Augmentasi) [Visual: `eda_split_overlap_comparison.png`].
   - Slide 4: Korpus Bilingual 24K & 8 Dimensi Zero Data Leakage [Visual: `eda_intents_distribution.png` & Donut Chart 12K ID vs 12K EN].
   - Slide 5: Arsitektur Wav2Vec 2.0 + 3 Slot Heads + Signal Hygiene (3,5s -> 5s, VAD -48 dBFS) [Visual: Diagram Blok Audio -> CNN Frozen -> 12 Transformer -> 3 Linear Heads].
   - Slide 6: Evaluasi Jujur: Evolusi Akurasi & Split A vs Split B1 [Visual: Bar Chart 0,83% -> 81,94% -> 92,26% -> 95,87% -> 99,14%].
   - Slide 7: Benturan Dunia Nyata (*Synthetic Prosody Trap*) -> GPU Pitch Shift + 124 Suara Asli Haikal [Visual: `eda_audio_spectrogram_examples.png` & `training_convergence_curves.png`].
   - Slide 8: Kompresi Produksi ONNX Dynamic INT8 [Visual: Infographic 360,34 MB -> 90,87 MB (3,97x) + Parity 0,000001].
   - Slide 9: Hasil Uji Lapangan Nyata 50 Kueri (Lonjakan 78% -> 92%) [Visual: Bar Chart Sebelum vs Sesudah Retraining + Breakdown Domain 100/100/100/90/70%].
   - Slide 10: Error Analysis Jujur: Membedah 4 Kasus Gagal dari 50 Kueri [Visual: Tabel 4 Kasus ID 3, 9, 10, 18 & Insight Perbaikan].
   - Slide 11: Implementasi Web Full-Stack & 3D Smart Home Walkthrough [Visual: Diagram FastAPI + React/Three.js + Slot Screenshot 2D/3D/FPP].
   - Slide 12: Kesimpulan Utama & Rencana Pengembangan Selanjutnya [Visual: Summary KPI Cards & Roadmap 3 Poin].

Untuk setiap slide, tuliskan format output sebagai:
- **Judul Slide**
- **Teks di Slide** (super ringkas & bersih, siap copas)
- **Komponen Visual / Gambar yang Dipasang** (jelaskan layout & file gambar/diagram mana yang dipakai)
- **Catatan Pembicara (Speaker Notes)** (skrip ngomong natural dalam Bahasa Indonesia untuk Yoga / Haikal yang langsung bisa dibaca saat presentasi di depan dosen).
```
