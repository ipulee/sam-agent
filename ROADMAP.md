# ROADMAP — Sovereign Agentic Memory (`sam-agent`)

## True Endgame (North Star, Bukan Sekadar Nomor Versi)
1. **Model-Immortal Sovereign Brain:** Organisme kognitif dalam 1 file SQLite kecil (<60 MB RAM) yang memisahkan *kecerdasan & ingatan* dari bobot model cloud. Model AI boleh berganti (Gemini → Groq → model lokal HP → model masa depan), tetapi identitas, ingatan, pelajaran kegagalan, dan keahlian tetap milik pengguna selamanya.
2. **Asymptotic Zero-Token Intelligence:** Kebalikan dari agen cloud yang makin boros — semakin lama `sam` hidup bersama penggunanya, semakin banyak pola kerja yang dikompilasi menjadi refleks lokal teruji, sehingga ketergantungan token LLM pada tugas rutin turun mendekati nol.
3. **Adaptive Agent-to-Agent Diplomacy:** `sam` mampu berkomunikasi dengan agen lain di luar sana (mis. protokol A2A / MCP), menegosiasikan aturan main secara adaptif (batas data, format, anggaran langkah, tingkat kepercayaan), dan mengingat reputasi tiap rekan agen untuk memperketat atau melonggarkan aturan di interaksi berikutnya. *(Bila dipasangkan opsional dengan `syn-os`, aturan hasil negosiasi ditegakkan secara deterministik tanpa mengubah independensi masing-masing proyek).*

---

## Kondisi Dasar Terukur Saat Ini (`v2.0.2`)
Snapshot nyata di Android Termux (Python 3.14.11) dari `python3 scripts/eval_memory_ab.py` (DB sementara, 0 kuota API, estimasi `ceil(len/4)`):
- `FTS5 hits  : 3/9 (avg 9.8 tok est)` — `3/3` pada catatan langsung (~22 tok/hit).
- `Graph2H    : 9/9 (avg 63.3 tok est)` — unggul di multi-hop & `SUPERSEDES`, tapi ~6× lebih mahal token rata-rata (6/9 kasus di fixture tersimpan di tabel entity/relation).

---

## Peta Jalan Bertahap

### Horizon 1 — Raw Truth, Zero-LLM Memory, & Protokol Negosiasi (`v2.1` → `v2.4`)
- **Langkah 1 (`v2.1.0`) — Immutable Raw Log & Hemat Token Recall:**
  - Tambah tabel `raw_events` (*append-only*, tidak pernah diringkas paksa) + FTS5 agar detail asli tidak hilang saat kurasi.
  - Mode *budget-aware* di `ICMStore.format_for_prompt()` untuk memangkas overhead token Graph2H pada pertanyaan langsung.
- **Langkah 2 (`v2.2.0`) — Zero-LLM Memory Operations:**
  - Ekstraksi entitas/relasi/pelajaran episodik secara deterministik (AST/kode/wikilink/aturan lokal) sebagai jalur default hemat kuota; LLM Curator hanya dipanggil opsional saat memang dibutuhkan.
- **Langkah 3 (`v2.3.0`) — Habit Compiler (LLM sebagai Compiler):**
  - Upgrade `sam/skills/distiller.py` & `sam/core/router.py` agar tugas berulang yang terbukti sukses (≥ 3×) dikompilasi menjadi alur DAG deterministik terverifikasi yang jalan dengan **0 token perencana**.
- **Langkah 4 (`v2.4.0`) — A2A Discovery & Adaptive Policy Negotiation:**
  - Tambah lapisan protokol antar-agen ringan (pure-Python `httpx` + JSON-RPC + *Agent Card*) beserta **negosiasi kontrak tugas** (batas akses, format, *budget*, *trust score* per agen di SQLite) + evaluasi jujur memori panjang (gaya LoCoMo / DolphinBench subset).

### Horizon 2 — Self-Evolving Mind & Small-Model Parity
- Deteksi mandiri saat kebiasaan/skill terkompilasi mulai usang akibat perubahan dunia nyata, menguji ulang asumsi di sandbox, dan mengoreksi kepercayaan lama tanpa menghapus log mentah.
- Kemampuan menjalankan tugas kompleks dengan model lokal kecil offline di HP (karena struktur ingatan & refleks lokal menanggung sebagian besar beban kerja).
- Negosiasi aturan otomatis antar-agen yang saling menguji klaim (bukan sekadar percaya teks balasan agen asing).

### Horizon 3 — Endgame Sejati
- Satu file `sam.db` menjadi hub memori & reputasi lintas seluruh alat AI penggunanya, menunjukkan kurva penurunan konsumsi token LLM menuju nol pada beban kerja rutin berulang, serta mampu berkolaborasi aman lintas agen asing dengan aturan yang beradaptasi dari pengalaman nyata.

---

## Aturan Keras Pengujian & Data (Wajib Dipatuhi AI & Manusia)
1. **Boundary-Only Mocking:** Mock (`httpx.MockTransport`, fake search provider) **HANYA** diizinkan di batas jaringan luar/API berbayar agar unit test tetap 0 kuota. **DILARANG** memalsukan mock untuk modul inti sendiri (`ICMStore`, `StateManager`, `RateLimitManager`, `Orchestrator`, `CoderAgent`, `MCPStdioClient`/`ICMMcpServer`).
2. **Jangan Ubah Test Demi Meluluskan Kode:** Jika ada test gagal karena keterbatasan desain, perbaiki kodenya atau tulis batasan jujurnya — jangan melonggarkan assertion agar terlihat hijau.
3. **Semua Angka Wajib By Data:** Setiap klaim hemat token, latensi, akurasi recall, atau pengurangan LLM call wajib berasal dari output perintah benchmark yang benar-benar dijalankan (bukan angka tebakan), lengkap dengan ukuran dataset, metode estimasi, dan skenario gagalnya.
4. **Independen 100%:** `sam-agent` harus tetap berfungsi penuh tanpa `syn-os`; integrasi `SynOSBridge` maupun protokol A2A bersifat opsional.
