# 🗺️ Semantic Topology-Based Consumer Risk Mapping

> **Pemetaan Risiko Konsumen Berbasis Topologi Semantik dari Ulasan Produk Skala Besar menggunakan Transformer Embeddings dan Density-Aware Clustering**

By **Koding Muda Nusantara**

---

## 📌 Overview

Proyek ini membangun sistem analitik end-to-end untuk **memetakan risiko konsumen** dari data ulasan produk skala besar. Pipeline menggabungkan:

- **Klasifikasi sentimen** menggunakan fine-tuned Transformer models (BERT, RoBERTa, DistilBERT, MiniLM, ModernBERT)
- **Semantic embedding** dengan Sentence Transformers (MiniLM-L6-v2)
- **Reduksi dimensi** dengan UMAP (2D untuk visualisasi, 5D untuk clustering)
- **Clustering topologi** dengan HDBSCAN
- **Risk scoring** per kluster berdasarkan rasio sentimen negatif dan kepadatan kluster
- **Analisis topologi lanjutan**: Co-occurrence graph, bridge detection, dan emerging issue detection

---

## 🏗️ Pipeline Architecture

```
Raw Product Reviews
        │
        ▼
  Data Preprocessing
  (cleaning, label mapping)
        │
        ▼
  Sentiment Classification
  (DistilBERT / MiniLM / RoBERTa / BERT / ModernBERT)
        │
        ▼
  Semantic Embedding
  (sentence-transformers/all-MiniLM-L6-v2 → 384-D vectors)
        │
        ▼
  Topology Preservation
  (UMAP: 384D → 2D visualization + 5D clustering)
        │
        ▼
  Density-Aware Clustering
  (HDBSCAN with approximate prediction)
        │
        ▼
  Semantic Labeling
  (c-TF-IDF per cluster)
        │
        ▼
  Risk Scoring & Tiering
  (HIGH / MEDIUM / LOW per cluster)
        │
        ▼
  Advanced Topology Analysis
  (Co-occurrence graph, Bridge detection, Emerging issues)
```

---

## ⚙️ Teknologi & Library

| Kategori | Library |
|----------|---------|
| Deep Learning | `torch`, `transformers`, `sentence-transformers` |
| Data Processing | `pandas`, `numpy`, `emoji`, `ruptures` |
| Dimensionality Reduction | `umap-learn`, `cuml` (GPU) |
| Clustering | `hdbscan` |
| Graph Analysis | `networkx` |
| Text Features | `scikit-learn` (CountVectorizer, MinMaxScaler) |
| Visualization | `matplotlib`, `seaborn` |
| Geometry | `scipy` (ConvexHull) |

---

## 🤖 Model yang Dibandingkan

Lima model Transformer di-fine-tune dan dibandingkan untuk klasifikasi sentimen:

| Model | Hugging Face Path |
|-------|-------------------|
| DistilBERT | `distilbert-base-uncased` |
| MiniLM | `microsoft/MiniLM-L12-H384-uncased` |
| RoBERTa | `roberta-base` |
| BERT | `bert-base-uncased` |
| ModernBERT | `answerdotai/ModernBERT-base` |

Model terbaik dipilih berdasarkan **F1-score** pada test set dan digunakan untuk inferensi pada seluruh corpus.

---

## 📊 Output & Visualisasi

Notebook menghasilkan beberapa output:

| File | Deskripsi |
|------|-----------|
| `stcrm_topology_map.png` | Peta topologi semantik seluruh kluster |
| `stcrm_risk_ranking_table.png` | Tabel ranking risiko per kluster |
| `stcrm_keyword_overlay.png` | Overlay keyword per kluster di ruang semantik |
| `model_comparison.png` | Perbandingan performa semua model |
| `confusion_matrix_<model>.png` | Confusion matrix per model |

---

## 🔢 Risk Scoring Formula

```
Risk Score = (0.3 × Density_Normalized) + (0.7 × Negative_Ratio)
```

| Tier | Threshold |
|------|-----------|
| 🔴 HIGH | Risk Score ≥ 0.70 |
| 🟡 MEDIUM | 0.50 ≤ Risk Score < 0.70 |
| 🟢 LOW | Risk Score < 0.50 |

---

## 🔍 Fitur Analitik Lanjutan

### Co-Occurrence Graph
Membangun graf antar-kluster berdasarkan HDBSCAN membership probability, lalu menghitung koneksi semantik antar topik ulasan.

### Bridge Detection
Mengidentifikasi ulasan yang berada di persimpangan antar dua kluster — menangkap konsumen yang mengalami lebih dari satu isu sekaligus.

### Emerging Issue Detection
Mendeteksi kluster yang **kecil namun padat dan negatif** — sinyal awal dari isu yang baru berkembang sebelum meluas.

---

## 🚀 Cara Menjalankan

1. **Buka di Google Colab** (disarankan, karena menggunakan GPU dan Google Drive)

2. **Mount Google Drive** dan sesuaikan path dataset:
   ```python
   PATH = '/content/drive/MyDrive/.../Dataset_train.csv'
   ```

3. **Install dependencies** (sudah ada di cell pertama):
   ```bash
   pip install transformers datasets torch sentence-transformers umap-learn hdbscan networkx ruptures emoji tqdm accelerate
   ```

4. **Install cuML** untuk UMAP GPU-accelerated (opsional, untuk data besar):
   ```bash
   git clone https://github.com/rapidsai/rapidsai-csp-utils.git
   python rapidsai-csp-utils/colab/rapids-colab.sh
   ```

5. **Jalankan semua cell** secara berurutan dari atas ke bawah.

---

## 📁 Format Dataset

Dataset berupa file `.csv` tanpa header dengan format:

| Kolom | Isi |
|-------|-----|
| `label` | `1` = negatif, `2` = positif |
| `title` | Judul ulasan produk |
| `review` | Teks ulasan |

---

## 📋 Training Configuration

```python
num_train_epochs       = 3
per_device_train_batch = 16
learning_rate          = 2e-5
weight_decay           = 0.01
eval_strategy          = 'epoch'
metric_for_best_model  = 'f1'
early_stopping_patience = 2
fp16                   = True  # jika CUDA tersedia
```

---

## 🔗 Referensi

- [Sentence-BERT](https://arxiv.org/abs/1908.10084) — Reimers & Gurevych (2019)
- [UMAP](https://arxiv.org/abs/1802.03426) — McInnes et al. (2018)
- [HDBSCAN](https://link.springer.com/chapter/10.1007/978-3-642-37456-2_14) — Campello et al. (2013)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)

---

## 📜 Lisensi

Proyek ini dibuat oleh **Koding Muda Nusantara** untuk keperluan riset dan edukasi.
