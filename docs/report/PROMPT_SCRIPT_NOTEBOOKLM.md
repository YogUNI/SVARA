# Panduan & Prompt Super Detail untuk Generate Script Presentasi di NotebookLM

Kalau lu mau generate atau poles ulang **script presentasi** langsung di **NotebookLM** biar sinkron 100% sama slide PDF yang baru jadi, ikutin langkah ini:

## 1. Sumber (Sources) yang Dicentang di NotebookLM
1. **Wajib Upload & Centang:** `SVARA_Smart_Voice_Assistant_(2).pdf` (file PPT 19 slide lu).
2. **Sangat Disarankan Ikut Dicentang:** [MATERI_PRESENTASI_NOTEBOOKLM_SVARA.md](file:///c:/Users/Axioo%20Pongo/SVARA/docs/report/MATERI_PRESENTASI_NOTEBOOKLM_SVARA.md) (supaya NotebookLM punya konteks sejarah TTS Ardi/Gadis, bug 3,5 detik, dan detail log eksperimen secara lengkap tanpa ngarang).

---

## 2. Prompt Lengkap (Tinggal Copy-Paste ke Chat NotebookLM)

```text
Bertindaklah sebagai pelatih presentasi dan co-pilot akademik untuk dua mahasiswa Teknik Informatika Universitas Mercu Buana yang "ambis", menguasai teknis Deep Learning secara mendalam, jujur terhadap data eksperimen, namun membawakan presentasi dengan gaya bicara manusia sehari-hari yang sopan ke dosen, luwes, mengalir natural, dan tidak kaku seperti membaca teks atau tulisan AI.

Nama presenter:
1. Yoga Gusti Rachmadi (Yoga) — Fokus pada audit dataset, pipeline TTS -> augmentasi, arsitektur wav2vec 2.0, paritas sinyal, eksperimen training/Split B1, debugging Prosody Trap, anchor calibration, kuantisasi ONNX INT8, & penutup roadmap.
2. Muhammad Vicky Haikal (Haikal) — Fokus pada pembukaan & latar belakang masalah End-to-End vs Cascaded, pengalaman uji lapangan 6 November yang anjlok ke 78%, integrasi demo Web 3D Digital Twin, hasil uji live 7 November (92%), dan bedah 4 error yang tersisa.

TUGAS UTAMA:
Buatkan NASKAH BICARA PRESENTASI LENGKAP (slide-by-slide, dari Slide 1 sampai Slide 19 tanpa satu slide pun terlewat atau digabung) berdasarkan isi visual dan angka pada sumber PDF `SVARA_Smart_Voice_Assistant_(2).pdf` (serta konteks teknis pendukung dari sumber materi SVARA jika tersedia).

ATURAN KETAT ISI & AKURASI DATA (WAJIB DIPATUHI):
1. Wajib ikuti urutan persis Slide 1 sampai Slide 19 pada PDF. Jangan mengubah, mengarang, atau membulatkan angka secara menyesatkan.
2. Jelaskan alur cerita sejarah proyeknya dengan jujur dan mengalir: mulai dari nemu dataset FSC (30.043 klip Bahasa Inggris) + sadar Split A tumpang tindih 100% (248/248 frasa) -> bikin frasa Indonesia sendiri pakai NLP Lexicon (4.495 frasa) -> disuarakan pakai Microsoft Edge Neural TTS (Ardi & Gadis, 8.990 klip) -> diaugmentasi akustik jadi 26.970 klip -> disusun dataset bilingual seimbang 24.000 klip (12k ID / 12k EN) dengan 0 kebocoran -> dilatih pakai wav2vec2-base (94,4M param, frozen CNN 7 layer + 12 Transformer + 3 decoupled heads) -> skor lab 99,14% bilingual dan 95,87% Split B1 -> TAPI saat uji mic live 6 November anjlok ke 78,00% karena bug frontend potong audio 3,5s dan Synthetic Prosody Trap -> diperbaiki pakai buffer 5,0s + GPU Pitch Shifting 10 profil nada manusia + SpecAugment + kalibrasi 124 rekaman suara asli Haikal (5x oversampling) -> dikompresi ke ONNX INT8 (90,87 MB) -> tembus 92,00% (46/50) pada uji live 7 November di Web 3D.
3. WAJIB TEKANKAN KEJUJURAN METRIK PADA SLIDE 13: Jelaskan secara eksplisit bahwa angka 100,00% pada Slide 13 adalah hasil Kalibrasi Domain Anchor pada 124 rekaman Haikal agar model mengenal karakteristik suara manusia asli—BUKAN klaim generalisasi unseen. Bukti generalisasi nyatanya adalah 50 kueri live pada Slide 16 (92,00%).
4. LURUSKAN 3 DETAIL KECIL DI VISUAL SLIDE SECARA HALUS SAAT BICARA (tanpa perlu menjelekkan slide):
   - Di Slide 3 grafik kiri tertulis kecil "5% Tumpang Tindih" di batang Data Latih: arahkan ucapan fokus pada fakta 100% tumpang tindih pada Data Uji Split A (248/248 frasa uji pernah muncul di data latih).
   - Di Slide 8 dan Slide 14 tertulis "Deviansi": saat diucapkan secara lisan, gunakan kata baku "deviasi".
   - Di Slide 18 terdapat 4 kotak layout tetapi hanya 3 kotak yang terisi (ID 3 & 9, ID 10, ID 18): jelaskan secara natural bahwa 4 kueri yang meleset dari 50 kueri (92%) itu mengerucut ke 3 pola akar masalah yang tampil di layar.

ATURAN GAYA BAHASA LISAN (ANTI-AI & ANTI-KAKU):
- Gunakan Bahasa Indonesia lisan mahasiswa yang sopan ke Bapak/Ibu Dosen (sapaan "Bapak/Ibu Dosen"), pakai kata ganti "kami" saat bicara formal atau "kita" saat menjelaskan logika teknis secara santai, boleh pakai diksi sehari-hari yang wajar & profesional (misalnya: "nah menariknya...", "awal-awalnya kami sempat kaget...", "jujur aja pas dites langsung...", "biar nggak berat di CPU...", "ternyata ketemu biang keroknya...").
- DILARANG KERAS memakai kalimat klise khas AI atau teks makalah kaku seperti: "Di era modern yang serba cepat ini", "Sebagaimana kita ketahui bersama", "Tidak dapat dipungkiri bahwa", "Mari kita selami lebih dalam", "Dengan demikian dapat disimpulkan bahwa", atau kalimat retoris berlebihan seperti "Luar biasa sekali, bukan?".
- Naskah ucapan HARUS berbentuk paragraf tutur siap baca (spoken script) dengan penanda intonasi ringan seperti `[jeda singkat]` atau **cetak tebal** di kata/angka yang perlu ditekankan—JANGAN menulis naskah bicara dalam bentuk poin-poin bullet!

FORMAT OUTPUT YANG DIMINTA:
Untuk SETIAP slide dari Slide 1 hingga Slide 19, tampilkan dengan struktur konsisten ini:
- **Slide [Nomor] — [Judul Singkat]**
- **Pembicara:** [Yoga / Haikal] | **Estimasi Durasi:** [contoh: ~45 detik]
- **Poin Visual yang Ditunjuk di Layar:** [1 kalimat singkat: bagian mana di slide yang perlu diarahkan/ditunjuk]
- **Script Bicara (Siap Ucap):** [Teks ucapan lengkap, mengalir, panjang pas ~90–140 kata per slide agar total durasi presentasi 19 slide berkisar 13–15 menit]
- **Kalimat Transisi ke Slide Berikutnya:** [1 kalimat penghubung yang mulus, termasuk kalimat operan kalau berganti pembicara antara Haikal dan Yoga]

TAMBAHAN DI AKHIR OUTPUT:
Setelah Slide 19 selesai, buatkan bagian **"Simulasi 8 Pertanyaan Kritis Dosen + Jawaban Siap Pakai"** yang membahas:
1. Perbedaan Split A vs Split B1 dan kenapa akurasi turun dari 99,60% ke 95,87%.
2. Mengapa tidak pakai Whisper/ASR + LLM saja (Cascaded) dibanding wav2vec2 End-to-End.
3. Bagaimana mengatasi keterbatasan data Bahasa Indonesia (TTS Ardi/Gadis + Prosody Trap).
4. Penjelasan jujur soal validasi 100% di Slide 13 (anchor calibration) vs 92% di uji live.
5. Kenapa latensi CPU masih 3,07 detik (RTF 1,2283) dan beda dengan angka 1,72 detik di live tester.
6. Kenapa akurasi di kategori Lighting (70%) lebih rendah dibanding Media/Appliances/System (100%).
7. Apakah kuantisasi INT8 merusak akurasi model? (jelaskan max deviasi 0,000001 & kompresi 3,97x).
8. Bagaimana mekanisme Reject Threshold 0,65 bekerja saat user salah bicara atau ada noise.
```
