# Panduan & Prompt untuk Generate Script Presentasi di NotebookLM

> **Catatan Batas Karakter NotebookLM:** Kolom chat NotebookLM membatasi panjang teks per pesan (sekitar ~2.000 karakter; kalau kepanjangan tombol panah kirim `↑` jadi abu-abu/tidak bisa diklik). Karena itu, gunakan **Versi Chat Langsung (< 1.800 karakter)** di bawah ini, atau masukkan versi lengkap sebagai **Catatan (`+ Buat catatan`)** di panel Sumber!

---

## 1. Sumber (Sources) yang Dicentang di NotebookLM
Pastikan sumber berikut sudah di-upload dan dicentang di panel kiri:
- `SVARA_Smart_Voice_Assistant_(2).pdf` (file PPT 19 slide lu)
- `MATERI_PRESENTASI_NOTEBOOKLM_SVARA.md` (dan boleh ikut dicentang file laporan Bab 1–8)

---

## 2. Prompt Versi Chat Langsung (Pas < 1.800 Karakter — Dijamin Bisa Dikirim)

### Langkah 1 — Copy-Paste Prompt Ini (Untuk Slide 1–10)
```text
Buatkan naskah bicara presentasi LENGKAP dari Slide 1 sampai Slide 19 berdasarkan sumber PDF SVARA_Smart_Voice_Assistant_(2).pdf dan sumber materi SVARA yang dicentang.

Gaya Bahasa & Presenter:
- Bahasa Indonesia lisan mahasiswa Teknik Informatika Universitas Mercu Buana yang "ambis", sopan ke Bapak/Ibu Dosen, luwes, mengalir natural, tidak kaku, dan BEBAS klise AI ("Di era modern...", "Tidak dapat dipungkiri...", "Luar biasa bukan?").
- Bagi 2 presenter + transisi operan:
  * Haikal (Muhammad Vicky Haikal): Slide 1-2, 11 (uji live 6 Nov anjlok 78%), 15-18 (demo 3D, hasil 92%, 4 error).
  * Yoga (Yoga Gusti Rachmadi): Slide 3-10 (audit FSC, TTS Ardi/Gadis 4.495 frasa -> 26.970 klip augmentasi -> 24k bilingual 0 bocor -> wav2vec2 94,4M param -> paritas sinyal -> 99,14% & Split B1 95,87%), 12-14 (solusi 3 lapis, anchor 124 rekaman Haikal 5x oversampling, ONNX INT8 90,87 MB), dan Slide 19.

Aturan Akurasi Wajib:
1. Ikuti urutan persis Slide 1-19 tanpa loncat/gabung dan jangan mengarang angka.
2. Slide 13: tegaskan 100,00% itu Kalibrasi Domain Anchor (124 klip Haikal), BUKAN generalisasi unseen (uji nyatanya 92,00% di Slide 16).
3. Luruskan halus saat bicara: Slide 3 fokus ke 100% overlap data uji Split A (248/248); Slide 8 & 14 baca "deviasi" (bukan deviansi); Slide 18 jelaskan 4 error mengerucut ke 3 pola kotak (ID 3 & 9, 10, 18).

Format per Slide (target total ~13-15 menit):
- Slide X - Judul | Pembicara & Durasi
- Poin Visual Ditunjuk (1 kalimat)
- Script Bicara (paragraf tutur siap baca ~100-130 kata, jangan bullet)
- Kalimat Transisi

Tulis Slide 1 sampai Slide 10 dulu biar detail dan nggak kepotong.
```

### Langkah 2 — Setelah Beres, Balas Chat Lanjutan Ini (Untuk Slide 11–19 + Q&A Dosen)
```text
Lanjutkan sekarang untuk Slide 11 sampai Slide 19 dengan gaya bahasa, pembagian Yoga/Haikal, aturan akurasi, dan format yang sama persis. Setelah Slide 19, tambahkan "Simulasi 8 Pertanyaan Kritis Dosen + Jawaban Siap Pakai" (bahas Split A vs B1, End-to-End vs Cascaded, TTS Prosody Trap, 100% Anchor vs 92% Live, latensi CPU 3.070 ms vs 1,72 s, error Lighting 70%, kompresi INT8 3,97x, dan Reject Threshold 0,65).
```

---

## 3. Alternatif Kalau Mau Sekali Jalan (Pakai Fitur "+ Buat catatan" di Sumber)
Jika ingin instruksi super detail masuk semua tanpa kena batas chat:
1. Di panel kiri **Sumber**, klik **`+ Buat catatan`**.
2. Paste versi prompt lengkap di bawah ini ke catatan tersebut, lalu klik titik tiga (`⋮`) -> **Konversi ke sumber** (pastikan ikut tercentang).
3. Di kolom chat tinggal ketik singkat:  
   `Jalankan instruksi dari sumber Catatan Prompt Script untuk membedah semua 19 slide pada SVARA_Smart_Voice_Assistant_(2).pdf. Mulai dari Slide 1-10 dulu.`

```text
Bertindaklah sebagai pelatih presentasi untuk dua mahasiswa Teknik Informatika Universitas Mercu Buana (Yoga Gusti Rachmadi & Muhammad Vicky Haikal) yang "ambis", menguasai Deep Learning, jujur terhadap data eksperimen, dan berbicara dengan Bahasa Indonesia sehari-hari yang sopan ke dosen, mengalir natural, tidak kaku seperti teks makalah/AI.

ATURAN KETAT ISI & AKURASI:
1. Wajib ikuti urutan persis Slide 1 sampai Slide 19 pada PDF SVARA_Smart_Voice_Assistant_(2).pdf tanpa melewatkan satu slide pun dan tanpa mengarang angka.
2. Jelaskan alur sejarah riset dengan jujur: temuan dataset FSC (30.043 klip Inggris) & tumpang tindih 100% Split A (248/248 frasa) -> bikin 4.495 frasa Indonesia (NLP Lexicon) -> TTS Ardi & Gadis (8.990 klip) -> augmentasi akustik (26.970 klip) -> dataset bilingual seimbang 24.000 klip (0 bocor) -> wav2vec2-base (94,4M param, frozen CNN 7 layer + 12 Transformer + 3 decoupled heads) -> skor lab 99,14% & Split B1 95,87% -> uji live 6 Nov anjlok 78,00% (bug 3,5s + Synthetic Prosody Trap) -> perbaikan buffer 5,0s + GPU Pitch Shifting 10 profil nada + SpecAugment + 124 rekaman asli Haikal (5x oversampling) -> ONNX INT8 (90,87 MB) -> uji live 7 Nov naik +14% jadi 92,00% (46/50) di Web 3D.
3. Slide 13 WAJIB ditegaskan: 100,00% adalah Kalibrasi Domain Anchor pada 124 rekaman Haikal, BUKAN klaim unseen generalization.
4. Luruskan halus 3 typo visual: Slide 3 fokus ke 100% overlap Split A (248/248 frasa); Slide 8 & 14 baca "deviasi"; Slide 18 jelaskan 4 error mengerucut ke 3 pola akar masalah (ID 3 & 9, ID 10, ID 18).
5. Gaya bahasa lisan siap ucap (bukan bullet points), dilarang klise AI ("Di era modern...", "Tidak dapat dipungkiri...", "Luar biasa sekali bukan?").
```
