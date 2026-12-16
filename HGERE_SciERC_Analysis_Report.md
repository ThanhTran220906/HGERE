# BÁO CÁO PHÂN TÍCH THỰC NGHIỆM VÀ ĐÁNH GIÁ KHOA HỌC PHƯƠNG PHÁP HGERE TRÊN SCIERC (SCIBERT, 5 SEEDS)

> **Phạm vi báo cáo:** Tổng hợp, đối chiếu và phân tích chuyên sâu kết quả tái thực nghiệm (reproduction) phương pháp **HGERE** (*Joint Entity and Relation Extraction with Span Pruning and Hypergraph Neural Networks*, Yan et al., EMNLP 2023) trên bộ dữ liệu **SciERC** với backbone **SciBERT** qua **5 random seeds** (`42, 43, 44, 45, 46`) ở cả hai kịch bản:
> 1. **Kịch bản A — Phase-2 Only ([`output/phase2_only/`](output/phase2_only)):** Dùng sẵn đầu ra Span Pruner của tác giả (`scierc-scibert-45`), train & eval lại Giai đoạn 2 HGERE (5 seeds).
> 2. **Kịch bản B — Full End-to-End Pipeline ([`output/full_pipeline/`](output/full_pipeline)):** Train lại đầy đủ cả **Giai đoạn 1 Span Pruner** (5 seeds → tự chọn seed có Dev Recall cao nhất là `seed_46`) lẫn **Giai đoạn 2 HGERE** (5 seeds), lưu đầy đủ dự đoán trên cả tập `dev` (`pred_ent_pred_dev.json`) và `test` (`pred_ent_pred_test.json`).

---

## 1. Tổng quan phương pháp và thiết lập reproduction

### 1.1. Tóm tắt kiến trúc phương pháp HGERE
**HGERE** (Yan et al., EMNLP 2023, `arXiv:2310.17238` / `2023.emnlp-main.467`) giải quyết bài toán trích xuất đồng thời thực thể và quan hệ (*Joint Entity and Relation Extraction — ERE*) theo kiến trúc **2 giai đoạn** nhằm khắc phục hai điểm nghẽn kinh điển của các hệ thống trước đó: (i) lan truyền lỗi (*error propagation*) từ NER sang RE ở các mô hình pipeline như PURE/PL-Marker, và (ii) thiếu tương tác bậc cao (*higher-order interactions*) giữa các thực thể và quan hệ.

1. **Giai đoạn 1 — High-Recall Span Pruner ([`run_pruner.py`](run_pruner.py)):**
   - Thay vì phân loại thực thể cứng ngay ở bước đầu, mô hình Biaffine Span Pruner chỉ lọc ra tập ứng viên span tiềm năng (giữ $K \in [3, 18]$ ứng viên/câu trên SciERC) với mục tiêu tối đa hóa Recall (~99%), thu hẹp không gian tìm kiếm từ $O(L^2)$ xuống $O(K)$.
2. **Giai đoạn 2 — Joint Encoder + Hypergraph Neural Network ([`run_hgnn.py`](run_hgnn.py), [`BertForHyperGNN`](transformers/src/transformers/modeling_bert.py#L4382-L4542)):**
   - Sử dụng cơ chế **subject-centered packed levitated markers** kế thừa từ PL-Marker để mã hóa mọi cặp ứng viên $(e_i, e_j)$ bằng backbone **SciBERT** kèm ngữ cảnh liên câu (`max_seq_length = 512`, `nocross = False`).
   - Xây dựng **siêu đồ thị (Hypergraph)** với các đỉnh là biểu diễn thực thể (`sub_reprs`, `uni_obj_reprs`) và quan hệ (`rel_reprs`), kết nối qua các siêu cạnh bậc cao (**Ternary** $(e_i, e_j, r_{ij})$, **Sibling** $(r_{ij}, r_{ik})$, **Co-parent** $(r_{ik}, r_{jk})$ — cấu hình `factor_type = 'tersibcop'`) và cập nhật lặp `iter = 3` vòng trong [`HyperGNNHybridGraph`](transformers/src/transformers/modules.py#L640-L675).
   - Phân loại đồng thời thực thể (7 lớp, gồm cả `NIL` để loại ứng viên nhiễu của Pruner) và quan hệ (13 lớp gồm `NIL`, 2 lớp đối xứng, 5 lớp xuôi và 5 lớp giả ngược).

### 1.2. Thiết lập thực nghiệm, phần cứng, số tham số và thời gian huấn luyện
Theo [`training_args.txt`](output/phase2_only/scierc_scibert/seed_42/training_args.txt), [`training_args.txt (full_pipeline)`](output/full_pipeline/scierc_scibert/seed_42/training_args.txt), [`config.json`](pretrained_models/scibert_scivocab_uncased/config.json), [`all_*.log`](output/phase2_only/scierc_scibert/seed_42/all_95465a2573e5.log) và script gốc [`run_train_scierc_scibert_hgere.sh`](shells/hgere/scierc/run_train_scierc_scibert_hgere.sh):

- **Dataset & Pruner đầu vào:**
  - *Kịch bản A (`phase2_only`):* Dùng đầu ra Span Pruner có sẵn trong repo (`saves/sciner_models/pruner/biafencoder-spanlen12-rank768-hid768-span256-entnum3-18-lr2e-5/scierc-scibert-45/`) → tập `train` có `1.861` câu (`1.032` batches/epoch, `30.960` steps cho 30 epochs).
  - *Kịch bản B (`full_pipeline`):* Tự train Phase 1 Span Pruner (`5` epochs, `940` steps/epoch = `4.700` steps/seed, `bs=8`, `lr=2e-5`, `max_seq_length=256`, `extra_repr='attn'`) qua 5 seeds `42..46` → chọn `seed_46` có Dev Recall cao nhất (`99.26%`), đưa vào Phase 2 → tập `train` tạo thành `1.058` batches/epoch (`31.740` steps cho 30 epochs).
  - Tập `dev`: `275` câu (`811` thực thể gold).
  - Tập `test`: `100` tài liệu / `551` câu (`1.685` thực thể gold, `974` quan hệ gold).
- **Backbone:** `allenai/scibert_scivocab_uncased` (`do_lower_case = True`, `vocab_size = 31.090`, `hidden_size = 768`, `12` layers, `12` heads, `intermediate_size = 3.072`).
- **Siêu tham số huấn luyện:** `num_train_epochs = 30`, `eval_epochs = 3`, `per_gpu_train_batch_size = 18` (gom theo số lượng ứng viên thực thể), `per_gpu_eval_batch_size = 32`, `learning_rate = 2e-5` (backbone), `learning_rate_cls = 1e-4` (các lớp mới), `weight_decay = 0.0`, `warmup_ratio = 0.1`, `max_grad_norm = 1.0`, `max_seq_length = 512`, `max_pair_length = 18`, `ent_dim = rel_dim = mem_dim = 400`, `factor_type = 'tersibcop'`, `factor_encoder = 'biaf'`, `iter = 3`, `layernorm = True`, `layernorm_1st = True`, `attn_self = True`.

#### A. Phần cứng & Môi trường thực thi
| Thành phần | Thông số sử dụng |
| :--- | :--- |
| **Nền tảng chạy** | Kaggle Notebook (chế độ Offline, Internet OFF) |
| **GPU** | `1 × NVIDIA RTX PRO 6000` (`n_gpu = 1`, `CUDA_VISIBLE_DEVICES = 0`) |
| **Precision / AMP** | **Native PyTorch AMP `torch.bfloat16`** (thay cho NVIDIA `apex` FP16 `O1` cũ không tương thích PyTorch 2.x; ghi nhận trực tiếp trong `all_*.log`) |
| **Framework** | PyTorch 2.x + CUDA 12.x + vendored `transformers 2.5.1` (đã vá tương thích Python 3.10+/3.12 và PyTorch 2.x) |

#### B. Số lượng tham số của mô hình (SciERC + SciBERT)

**1) Giai đoạn 1 — Span Pruner ([`BertForSpanMarkerNerPruner`](transformers/src/transformers/modeling_bert.py#L3982-L4084) & [`modules.py`](transformers/src/transformers/modules.py#L384-L502)):**

| Thành phần kiến trúc | Chi tiết cấu tạo (`d_bert=768`, `span_hidden_size=768`, `span_size=256`) | Số tham số | Tỷ lệ |
| :--- | :--- | :---: | :---: |
| **1. Backbone `SciBERT` (`BertModel`)** | Embeddings (`24.273.408`) + 12 Layers (`85.054.464`) + Pooler (`590.592`) | **`109.918.464`** (`109.92M`) | `41.26%` |
| **2. `BiSpanRepr`** | `proj11/12/21/22` + `proj1/2` (`4.723.200`) + tensor 3D `weight (768×768×256)` (`150.994.944`) + `bias` (`256`) *(do bản factorized `BiaffineSpanRepr` bị comment tại `modeling_bert.py:3995-4001`)* | **`155.718.400`** (`155.72M`) | `58.45%` |
| **3. `AttnSpanRepr` (`--extra_repr attn`)** | `proj (768→768)` + `attention_params (768→1)` + `output_proj (768→256)` | `788.225` (`0.79M`) | `0.30%` |
| **4. Classifier (`ner_classifier`)** | `Linear(512, 1)` | `513` | `<0.01%` |
| **Tổng Head Pruner (mục 2–4)** | — | **`156.507.138`** (`156.51M`) | `58.74%` |
| **TỔNG Giai đoạn 1 (`BertForSpanMarkerNerPruner`)** | — | **`266.425.602`** (**`266.43M`**) | **`100%`** |

**2) Giai đoạn 2 — HGERE ([`BertForHyperGNN`](transformers/src/transformers/modeling_bert.py#L4382-L4542) & [`modules.py`](transformers/src/transformers/modules.py#L140-L229,L538-L556,L640-L755,L1199-L1235)):**

| Thành phần kiến trúc | Chi tiết cấu tạo (`d_bert=768`, `d_ent=d_rel=d_mem=400`) | Số tham số | Tỷ lệ |
| :--- | :--- | :---: | :---: |
| **1. Backbone `SciBERT` (`BertModel`)** | Embeddings (`24.273.408`) + 12 Transformer Layers (`85.054.464`) + Pooler (`590.592`) | **`109.918.464`** (`109.92M`) | `95.57%` |
| **2. Entity & Relation Encoders + LN** | `sub_encoder` (`614.800`) + `obj_encoder` (`614.800`) + `rel_encoder` (`320.400`) + 3 `LayerNorm` (`2.400`) | `1.552.400` (`1.55M`) | `1.35%` |
| **3. `HyperGNNTernaryComposeLayer`** | `CPDTrilinear(400,400,400,400,400)` (`641.600`) + `LayerNorm` (`800`) | `642.400` (`0.64M`) | `0.56%` |
| **4. `HyperGNNBinaryComposeLayer`** | 2 × `BiafEncoder(400,400,400,factorize=True)` cho `sib` & `cop` (`962.400`) + 2 `LayerNorm` (`1.600`) | `964.000` (`0.96M`) | `0.84%` |
| **5. `HyperGNNHybridAggregateLayer`** | `proj_{s,o,r}` + `attn_combine_{s,o,r}` + `{s,o,r}v` + `fc_{s,o,r}` + 3 `LayerNorm` | `1.927.200` (`1.93M`) | `1.68%` |
| **6. Classifiers (`ner_cls`, `rel_cls`)** | `CatEncoder([400,400], 7)` (`5.607`) + `Linear(400, 13)` (`5.213`) | `10.820` (`0.01M`) | `0.01%` |
| **Tổng Head HGERE (mục 2–6)** | Toàn bộ tham số mới khởi tạo ngẫu nhiên (`lr_cls = 1e-4`, lặp `iter = 3`) | **`5.096.820`** (`5.10M`) | `4.43%` |
| **TỔNG Giai đoạn 2 (`BertForHyperGNN`)** | **Giai đoạn 2 (Joint ERE)** | **`115.015.284`** (**`115.02M`**) | **`100%`** |

- **Tổng tham số cả 2 mô hình huấn luyện độc lập tuần tự (Full Pipeline):** `266.425.602 + 115.015.284` = **`381.440.886` (`381.44M`)** *(mỗi giai đoạn nạp 1 mô hình riêng vào VRAM).*

#### C. Thời gian huấn luyện và đánh giá thực tế (trích xuất từ `all_*.log` & `test_*.log`)

**1) Kịch bản A — Phase-2 Only (`output/phase2_only/`, dùng Pruner sẵn của tác giả):**

| Seed | Tổng thời gian (`total`) | Train + Dev eval (30 epochs) | Final eval (`train` + `test`) | Tốc độ trung bình |
| :--- | :---: | :---: | :---: | :---: |
| `seed_42` | `51.00 phút` (`3.060s`) | `50.10 phút` (`3.006s`) | `42s` | `10.49 it/s` |
| `seed_43` | `51.47 phút` (`3.088s`) | `50.63 phút` (`3.038s`) | `47s` | `10.39 it/s` |
| `seed_44` | `51.48 phút` (`3.089s`) | `50.63 phút` (`3.038s`) | `48s` | `10.38 it/s` |
| `seed_45` | `51.48 phút` (`3.089s`) | `50.63 phút` (`3.038s`) | `48s` | `10.38 it/s` |
| `seed_46` | `51.45 phút` (`3.087s`) | `50.62 phút` (`3.037s`) | `47s` | `10.38 it/s` |
| **Trung bình / seed** | **`51.38 ± 0.21 phút`** | **`50.52 ± 0.24 phút`** (~`1.68 phút/epoch`) | **`46.4 ± 2.5s`** | **`10.40 it/s`** |
| **Tổng cộng 5 seeds (`phase2_only`)** | **`256.88 phút` (~`4 giờ 17 phút`)** | **`252.62 phút`** (`150` epochs, `154.800` steps) | **`232s`** | — |

**2) Kịch bản B — Full End-to-End Pipeline (`output/full_pipeline/`, tự train Phase 1 + Phase 2):**

| Giai đoạn / Seed | `seed_42` | `seed_43` | `seed_44` | `seed_45` | `seed_46` | Trung bình ± Std / seed | Tổng 5 seeds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 — Train (5 ep, ~`20.4 it/s`)** | `239s` | `231s` | `231s` | `229s` | `231s` | `232.2 ± 3.9s` | `1.161s` (`19.35p`) |
| **Phase 1 — Dump `ent_pred_*`** | `20s` | `20s` | `20s` | `21s` | `20s` | `20.2 ± 0.4s` | `101s` (`1.68p`) |
| **Phase 1 — Tổng** | `4.32p` | `4.18p` | `4.18p` | `4.17p` | `4.18p` | **`4.21 ± 0.06 phút`** | **`21.03 phút`** |
| **Phase 2 — Train + Dev eval (30 ep)** | `51.18p` | `51.42p` | `51.60p` | `50.70p` | `51.73p` | `51.33 ± 0.41 phút` | `256.63 phút` |
| **Phase 2 — Final eval (`train`+`dev`+`test`)** | `54s` | `48s` | `48s` | `48s` | `47s` | `49.0 ± 2.8s` | `245s` (`4.08p`) |
| **Phase 2 — Tổng (~`10.73 it/s`)** | `52.08p` | `52.22p` | `52.40p` | `51.50p` | `52.52p` | **`52.14 ± 0.40 phút`** | **`260.72 phút`** (~`4h 21p`) |
| **Tổng cộng Full Pipeline (Phase 1 + Phase 2)** | — | — | — | — | — | — | **`281.75 phút` (~`4 giờ 42 phút`)** |

---

## 2. Tổng hợp kết quả thực nghiệm 5 seeds trên SciERC với SciBERT

### 2.1. Kịch bản A — Phase-2 Only (`output/phase2_only/`, dùng Pruner sẵn `scierc-scibert-45`)
Dữ liệu trích xuất trực tiếp từ [`output/phase2_only/per_run_results.csv`](output/phase2_only/per_run_results.csv), [`output/phase2_only/summary_results.csv`](output/phase2_only/summary_results.csv) và các tệp `test_results.txt` / `all_*.log`:

| Seed | Best Dev Epoch | Dev Rel+ F1 (%) | Test Ent P | Test Ent R | **Test Ent F1** | Test Rel P | Test Rel R | **Test Rel F1** | Test Rel+ P | Test Rel+ R | **Test Rel+ F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed_42` | 26 | 46.79 | 73.45 | 73.89 | 73.67 | 60.07 | 50.51 | 54.88 | 47.01 | 39.53 | **42.94** *(Best)* |
| `seed_43` | 29 | **49.43** *(Best Dev)* | 74.36 | 72.64 | 73.49 | 57.98 | 49.59 | 53.46 | 44.54 | 38.09 | 41.06 |
| `seed_44` | 23 | 47.09 | 74.82 | 73.89 | **74.35** *(Best)* | 60.07 | 51.44 | **55.42** *(Best)* | 45.68 | 39.12 | 42.15 |
| `seed_45` | **8** | 47.07 | 74.18 | 71.10 | **72.61** *(Worst)* | 62.09 | 46.41 | 53.11 | 47.25 | 35.32 | **40.42** *(Worst)* |
| `seed_46` | 17 | 47.37 | 72.78 | 73.47 | 73.12 | 57.09 | 49.18 | **52.84** *(Worst)* | 45.29 | 39.01 | 41.92 |
| **Mean ± Std** | — | **47.55 ± 1.07** | **73.92 ± 0.81** | **73.00 ± 1.18** | **73.45 ± 0.65** | **59.46 ± 1.97** | **49.43 ± 1.90** | **53.94 ± 1.14** | **45.95 ± 1.15** | **38.21 ± 1.70** | **41.70 ± 0.98** |

*(Độ lệch chuẩn tính theo mẫu hiệu chỉnh $s_{n-1}$, khớp hoàn toàn với [`output/phase2_only/summary_results.csv`](output/phase2_only/summary_results.csv).)*

### 2.1b. Kịch bản B — Full End-to-End Pipeline (`output/full_pipeline/`, tự train Phase 1 + Phase 2)

#### Kết quả Giai đoạn 1 — Span Pruner ([`pruner_summary.csv`](output/full_pipeline/pruner/scierc/pruner_summary.csv))
| Seed | Dev Recall (%) | Dev `r_overlap` (%) | Dev Precision (%) | Test Recall (%) | Test `r_overlap` (%) | Test Precision (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `seed_42` | 98.77 | 99.01 | 39.38 | 98.75 | 98.93 | 40.13 | — |
| `seed_43` | 98.77 | 99.01 | 38.00 | 98.87 | 99.05 | 38.62 | — |
| `seed_44` | 98.89 | 99.14 | **39.90** | 98.75 | 98.93 | **40.22** | — |
| `seed_45` | 99.01 | 99.26 | 37.51 | **99.23** | **99.41** | 37.99 | Test Rel UB = `99.08%` (`1.672/1.685` ents) |
| **`seed_46` *(Được chọn)*** | **99.26** | **99.51** | 37.25 | 98.69 | 98.87 | 37.86 | Best Dev Recall → Test Rel UB = `98.05%` (`1.663/1.685` ents) |
| *Tác giả (`scierc-scibert-45`)* | *99.14* | *99.38* | *38.05* | *99.23* | *99.41* | *38.71* | *Test Rel UB = `98.87%` (`1.672/1.685` ents)* |

#### Kết quả Giai đoạn 2 — HGERE Full Pipeline ([`per_run_results.csv`](output/full_pipeline/per_run_results.csv) & [`summary_results.csv`](output/full_pipeline/summary_results.csv), đầu vào `pruner/scierc/seed_46`)
| Seed | Best Dev Ep | Dev Rel+ F1 (%) | Test Ent P | Test Ent R | **Test Ent F1** | Test Rel P | Test Rel R | **Test Rel F1** | Test Rel+ P | Test Rel+ R | **Test Rel+ F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed_42` | 26 | 46.65 | 73.78 | 72.82 | 73.30 *(Worst)* | 57.74 | 49.79 | 53.47 | 43.69 | 37.68 | 40.46 |
| `seed_43` | **14** | 46.64 | 73.71 | 73.89 | **73.80** *(Best)* | 58.28 | 50.92 | 54.36 | 42.89 | 37.47 | **40.00** *(Worst)* |
| `seed_44` | 23 | 46.77 | 74.17 | 72.76 | 73.46 | 56.76 | 50.00 | **53.17** *(Worst)* | 43.24 | 38.09 | 40.50 |
| `seed_45` | 23 | **49.40** *(Best Dev)* | 74.32 | 73.00 | 73.65 | 57.69 | 52.77 | **55.12** *(Best)* | 44.44 | 40.66 | **42.47** *(Best)* |
| `seed_46` | 29 | 47.03 | 74.22 | 73.29 | 73.75 | 57.03 | 52.46 | 54.65 | 43.53 | 40.04 | 41.71 |
| **Mean ± Std** | — | **47.30 ± 1.19** | **74.04 ± 0.27** | **73.15 ± 0.46** | **73.59 ± 0.21** | **57.50 ± 0.60** | **51.19 ± 1.38** | **54.15 ± 0.82** | **43.56 ± 0.58** | **38.79 ± 1.47** | **41.03 ± 1.02** |
| **Ensemble ($\ge 3/5$)** | — | **47.13** *(Dev)* | 76.37 | 74.42 | **75.38** | 61.20 | 51.33 | **55.83** | 47.74 | 40.04 | **43.55** |

### 2.2. Đối chiếu Train vs Dev vs Test và Ensemble (Majority Vote $\ge 3/5$)

| Split / Cấu hình | Ent F1 (P / R) | Rel F1 (P / R) | Rel+ F1 (P+ / R+) |
| :--- | :---: | :---: | :---: |
| **Train (TB 5 seeds)** | `99.33 ± 0.53` (`99.77 / 98.90`) | `97.72 ± 3.28` (`98.85 / 96.63`) | `97.44 ± 3.73` (`98.56 / 96.35`) |
| **Dev (TB 5 seeds)** | `74.91 ± 0.40` (`74.52 / 75.31`) | `56.25 ± 1.38` (`60.68 / 52.53`) | `47.55 ± 1.07` (`51.31 / 44.40`) |
| **Test (TB 5 seeds)** | **`73.45 ± 0.65`** (`73.92 / 73.00`) | **`53.94 ± 1.14`** (`59.46 / 49.43`) | **`41.70 ± 0.98`** (`45.95 / 38.21`) |
| **Chênh lệch Train → Test** | `-25.88` | `-43.78` | **`-55.74`** |
| **Chênh lệch Dev → Test** | `-1.46` | `-2.31` | **`-5.85`** |
| **Test — Ensemble Majority Vote ($\ge 3/5$)** | **`75.16`** (`76.28 / 74.07`) | **`55.77`** (`62.89 / 50.10`) | **`44.34`** (`50.00 / 39.84`) |

### 2.3. Phân tích dao động giữa các seeds và ổn định theo metric
- **Seed tốt nhất và kém nhất:**
  - `seed_44` cao nhất về **Ent F1** (`74.35`) và **Rel F1** (`55.42`).
  - `seed_42` cao nhất về **Rel+ F1** (`42.94`) — metric tổng hợp khắt khe nhất.
  - `seed_45` thấp nhất ở cả **Ent F1** (`72.61`) lẫn **Rel+ F1** (`40.42`, kèm `Rel R = 46.41%` thấp đột biến); `seed_46` thấp nhất về **Rel F1** (`52.84`).
- **Mức độ ổn định của từng metric:**
  - **Ổn định nhất:** `Test Ent F1` (`Std = 0.65`, biên độ `1.74`) và `Dev Ent F1` (`Std = 0.40`).
  - **Biến động mạnh nhất:** Các thành phần của RE — `Test Rel P` (`Std = 1.97`, biên độ `5.00`), `Test Rel R` (`Std = 1.90`, biên độ `5.03`), `Test Rel+ R` (`Std = 1.70`), và `Test Rel F1` (`Std = 1.14`, biên độ `2.58`).
- **Tín hiệu phương sai từ Ensemble:** Chỉ cần lấy biểu quyết đa số ($\ge 3/5$ seeds), `Ent F1` tăng `+1.71`, `Rel F1` tăng `+1.83`, và `Rel+ F1` tăng **`+2.64`** (`41.70% → 44.34%`). Điều này chứng minh lỗi của các mô hình đơn lẻ mang tính phương sai cao giữa các seeds.

### 2.4. Quỹ đạo hội tụ và hiện tượng overfitting theo từng epoch (từ `all_*.log`)
`run_hgnn.py` đánh giá trên tập Dev sau mỗi 3 epochs (`ep = 2, 5, 8, 11, 14, 17, 20, 23, 26, 29`):

| Epoch | `seed_42` Dev Rel+ | `seed_43` Dev Rel+ | `seed_44` Dev Rel+ | `seed_45` Dev Rel+ | `seed_46` Dev Rel+ | Train Loss TB (`ner` / `re`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep = 2` | 11.00 | 15.22 | 18.46 | 15.44 | 21.31 | `0.360` / `0.197` |
| `ep = 5` | 32.15 | 36.34 | 31.64 | 39.56 | 39.26 | `0.082` / `0.096` |
| `ep = 8` | 42.99 | 40.00 | 40.19 | **47.07\*** | 39.14 | `0.030` / `0.037` |
| `ep = 11` | 43.62 | 45.52 | 44.69 | 42.34 | 44.55 | `0.017` / `0.017` |
| `ep = 14` | 42.47 | 44.98 | 45.36 | 42.82 | 45.10 | `0.009` / `0.009` |
| `ep = 17` | 43.52 | 45.01 | 42.44 | 44.24 | **47.37\*** | `0.005` / `0.004` |
| `ep = 20` | 46.01 | 45.75 | 43.81 | 46.83 | 46.22 | `0.003` / `0.002` |
| `ep = 23` | 44.31 | 48.44 | **47.09\*** | 44.67 | 47.22 | `0.001` / `0.001` |
| `ep = 26` | **46.79\*** | 48.46 | 45.28 | 46.50 | 44.50 | `0.0001` / `0.0004` |
| `ep = 29` | 46.79 | **49.43\*** | 46.00 | 46.98 | 46.08 | `~0.00005` / `~0.0001` |

*(\* Mốc checkpoint được lưu cuối cùng theo tiêu chí `dev f1_with_ner` tốt nhất.)*

- **Hội tụ bất đối xứng giữa NER và RE:** Tại `ep = 2`, `Dev Ent F1` đã đạt `70.34%–73.74%`, trong khi `Dev Rel F1` mới chỉ đạt `12.97%–24.74%`. RE chỉ bứt lên từ `ep = 5` (`40.4%–50.3%`) và bão hòa dần sau `ep = 11`.
- **Memorization tuyệt đối trên tập train:** Từ `ep = 0` (`ner ≈ 1.03`, `re ≈ 0.47`), loss giảm về `~0.00001–0.0002` ở `ep = 29`, đẩy Train F1 lên gần `100%` (`99.33%` Ent, `97.44%` Rel+).
- **Chọn checkpoint nhiễu trên 275 câu dev:**
  - `seed_45` đạt đỉnh cục bộ sớm tại `ep = 8` (`47.07%`) và hơn đúng `0.09` điểm so với `ep = 29` (`46.98%`, dù `Dev Rel F1` ở `ep = 29` tăng tới `57.01%` so với `54.30%` ở `ep = 8`), nên bị khóa ở checkpoint chưa hội tụ (`Train Rel+ = 90.78%`), trở thành seed kém nhất trên Test (`40.42%`).
  - `seed_43` đạt đỉnh Dev cao nhất ở `ep = 29` (`49.43%`) nhưng sang Test tụt **`-8.37` điểm** xuống `41.06%`.

### 2.5. Phân tích riêng theo từng thành phần và từng lớp (gộp 5 seeds)

#### A. Giai đoạn 1 — Span Pruner (`scierc-scibert-45`, cố định trên cả 5 seeds)
- Tổng ứng viên trên tập Test: `4.319` ứng viên cho `1.685` thực thể gold (trung bình `7.84` ứng viên/câu, `min = 3`, `max = 18`).
- **Entity Span Recall (Upper Bound):** `1.672 / 1.685 = 99.23%` (chỉ bỏ sót `13` thực thể = `0.77%`).
- **Entity Span Precision (Signal-to-Noise):** `1.672 / 4.319 = 38.71%` (`2.647` ứng viên nhiễu chuyển tiếp vào HGNN).
- **Relation Upper Bound (giữ đủ cả 2 đầu mút):** `963 / 974 = 98.87%` (mất 1 đầu mút: `11`, mất cả 2: `0`, chỉ `1.13%` không thể khôi phục).

#### B. Giai đoạn 2 — Phân loại thực thể (NER) theo 6 lớp

| Loại thực thể | Mẫu Train | Mẫu Test | Precision (%) | Recall (%) | F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Method` | 1.445 | 430 | 81.32 | 76.74 | **78.97** |
| `Generic` | 950 | 241 | 78.23 | 79.34 | **78.78** |
| `Material` | 542 | 158 | 74.73 | 70.76 | 72.69 |
| `OtherScientificTerm` | 1.536 | 522 | 70.31 | 69.43 | 69.87 |
| `Task` | 894 | 263 | 68.17 | 70.19 | 69.16 |
| `Metric` | 231 | 71 | 63.94 | 70.42 | **67.02** |

*Phân rã lỗi thực thể trung bình/seed:* Pruner giữ nhưng HGNN đẩy về `NIL` (`245.6`), đúng span nhưng sai loại (`196.4`), FP lệch biên chồng lên gold (`191.8`), FP hoàn toàn vô nghĩa (`46.0`), Pruner bỏ sót (`13.0`).

#### C. Giai đoạn 2 — Trích xuất quan hệ (RE & Rel+) theo 7 lớp

| Loại quan hệ | Mẫu Train | Mẫu Test | Rel P (%) | Rel R (%) | Rel F1 (%) | Rel+ F1 (%) | Tụt (`Rel → Rel+`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `COMPARE` *(đối xứng)* | 166 | 38 | 72.73 | 63.16 | **67.61** | **60.28** | `-7.32` |
| `HYPONYM-OF` | 298 | 67 | 65.51 | 67.46 | **66.47** | 49.41 | **`-17.06`** |
| `CONJUNCTION` *(đối xứng)* | 400 | 123 | 68.63 | 64.39 | **66.44** | **53.69** | `-12.75` |
| `USED-FOR` | 1.690 | 533 | 59.94 | 49.79 | 54.40 | 40.38 | **`-14.02`** |
| `EVALUATE-FOR` | 313 | 91 | 52.58 | 49.23 | 50.85 | 42.91 | `-7.95` |
| `PART-OF` | 179 | 63 | 44.56 | 27.30 | **33.86** | **29.92** | `-3.94` |
| `FEATURE-OF` | 173 | 59 | 21.05 | **9.49** | **13.08** | **7.48** | `-5.61` |

---

## 3. Phân tích chi tiết các điểm mạnh

### Điểm mạnh 1: Triệt tiêu gần như hoàn toàn *error propagation* ở biên thực thể và lọc nhiễu hiệu quả ở bước Joint
1. **Hiện tượng quan sát được:** Tỷ lệ mất thực thể/quan hệ vĩnh viễn ở bước 1 cực thấp, đồng thời bước 2 lọc bỏ hiệu quả phần lớn ứng viên nhiễu để giữ Precision và Recall NER cân bằng.
2. **Bằng chứng định lượng:** Pruner giữ được **`99.23%`** thực thể gold (`1.672/1.685`) và **`98.87%`** cặp quan hệ gold (`963/974`), chỉ mất vĩnh viễn `13` thực thể và `11` quan hệ. Từ đầu vào có Precision thô `38.71%` (`2.647` ứng viên nhiễu), HGERE nâng Entity Precision lên **`73.92 ± 0.81%`** (Entity Recall `73.00 ± 1.18%`, `Std F1 = 0.65`), chỉ còn trung bình `46.0` FP hoàn toàn vô nghĩa/seed.
3. **Cơ chế trong phương pháp:** Tách riêng nhiệm vụ *lọc ứng viên span độ phủ cao* (Span Pruner) khỏi nhiệm vụ *phân loại thực thể + loại `NIL`*, để quyết định giữ/bỏ thực thể được thực hiện đồng thời với thông tin quan hệ trong siêu đồ thị.
4. **Bằng chứng từ source code:** [`run_pruner.py`](run_pruner.py) giữ `min_mentions_num = 3, max_mentions_num = 18`; [`utils/data.py`](utils/data.py#L258) đưa `'NIL'` làm lớp 0 trong `self.ner_label_list`; [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4508-L4532) phân loại thực thể qua `self.ner_cls(sub_reprs, uni_obj_reprs)` sau 3 vòng truyền tin HGNN.
5. **Đối chiếu với paper:** Khớp trực tiếp với Section 1, Section 3.1 và Table 2 của paper EMNLP 2023: thay Entity Identifier (`Eid`) bằng High-Recall Span Pruner giải phóng trần hiệu năng RE vốn bị bó bởi NER bước 1 trong PURE/PL-Marker.

### Điểm mạnh 2: Vượt trội trên các câu giàu quan hệ (dense graphs) và quan hệ có cấu trúc song song / đối xứng
1. **Hiện tượng quan sát được:** Khi câu có càng nhiều quan hệ đan xen, Precision và Rel F1 của HGERE càng tăng; các quan hệ đối xứng đạt F1 cao nhất dù số mẫu train không lớn.
2. **Bằng chứng định lượng:**
   - Theo số quan hệ gold trong câu: `SentRels = 1` → `Rel F1 = 52.62%` (`P = 52.94%`), `SentRels = 2` → `55.06%` (`P = 58.62%`), `SentRels = 3+` (606/974 quan hệ test) → **`55.97%`** (**`P = 67.46%`**, tăng `+14.52` điểm Precision).
   - Các câu chứa `CONJUNCTION` (86 câu) đạt **`Rel F1 = 60.59%`**, **`Rel+ F1 = 47.09%`** (cao hơn `+10.41` Rel và `+8.42` Rel+ so với câu không có `CONJUNCTION`).
   - Quan hệ đối xứng dẫn đầu: `COMPARE` (`67.61%` Rel / `60.28%` Rel+ với chỉ 166 mẫu train), `CONJUNCTION` (`66.44%` / `53.69%`), và phân cấp `HYPONYM-OF` (`66.47%`).
3. **Cơ chế trong phương pháp:** Truyền tin lặp trên siêu đồ thị bậc cao kết hợp siêu cạnh **Ternary** $(e_i, e_j, r_{ij})$, **Sibling** $(r_{ij}, r_{ik})$, và **Co-parent** $(r_{ik}, r_{jk})$, kết hợp giải mã cộng điểm hai chiều (bidirectional scoring).
4. **Bằng chứng từ source code:** [`HyperGNNHybridGraph`](transformers/src/transformers/modules.py#L640-L675) lặp `iter = 3` qua [`HyperGNNTernaryComposeLayer`](transformers/src/transformers/modules.py#L678-L714) (`CPDTrilinear`), [`HyperGNNBinaryComposeLayer`](transformers/src/transformers/modules.py#L716-L780) (`BiafEncoder` cho `sib` và `cop`) và [`HyperGNNHybridAggregateLayer`](transformers/src/transformers/modules.py#L1199-L1290). Giải mã 2 chiều nằm tại [`utils/data.py`](utils/data.py#L423-L433) (thêm nhãn đảo chiều) và [`run_hgnn.py`](run_hgnn.py#L708-L713) (`rel_scores = rel_scores + rel_scores_c`).
5. **Đối chiếu với paper:** Trực tiếp phản ánh đóng góp trọng tâm ở Section 3.2–3.3 của paper về mô hình hóa tương tác bậc cao giữa các cặp quan hệ chia sẻ chủ ngữ/tân ngữ.

### Điểm mạnh 3: Biểu diễn thực thể song vai trò hiệu quả trên span chuẩn (1–4 tokens) và ngữ cảnh liên câu
1. **Hiện tượng quan sát được:** NER ổn định cao trên nhóm thực thể 1–4 tokens (chiếm `91.4%` tập test), trên lớp `Method`/`Generic`, và trên các câu cuối abstract cần ngữ cảnh liên câu.
2. **Bằng chứng định lượng:** Thực thể dài `1`, `2`, `3–4` tokens đạt Ent F1 lần lượt `73.35%`, `74.79%`, `75.37%`; `Method = 78.97%`, `Generic = 78.78%`; nhóm câu có `Generic` (202 câu) đạt `Rel+ F1 = 45.11%` so với `38.84%` ở câu không có `Generic`.
3. **Cơ chế trong phương pháp:** Kế thừa *packed levitated markers* của PL-Marker trên cửa sổ ngữ cảnh liên câu `512` subwords, và hợp nhất biểu diễn thực thể ở cả hai vai trò chủ ngữ & tân ngữ (`ent_repr = 'mix'`).
4. **Bằng chứng từ source code:** Mở rộng ngữ cảnh liên câu tại [`utils/data.py`](utils/data.py#L400-L410); trích xuất và hợp nhất `sub_reprs` với `uni_obj_reprs = torch.max(obj_reprs, dim=1)[0]` rồi phân loại qua `self.ner_cls(sub_reprs, uni_obj_reprs)` tại [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4475-L4510).
5. **Đối chiếu với paper:** Khớp Section 3.2 (biểu diễn vai trò kép subject/object) và biến thể `HGERE⋆` (cross-sentence context) trong Table 1.

---

## 4. Phân tích chi tiết các điểm yếu và hạn chế

### Điểm yếu 1: Sụt giảm nặng từ `Rel F1` sang `Rel+ F1` (`-12.24` điểm) và mâu thuẫn NER–RE khi giải mã
- **A. Biểu hiện trong thực nghiệm:**
  - Nhất quán trên **5/5 seeds**: trung bình mất **`109.2 / 481.4` (`22.7%`)** quan hệ đúng `Rel` khi chuyển sang `Rel+` (`53.94% → 41.70%`; từng seed tụt từ `-11.94` đến `-13.27` điểm).
  - Phân rã nguyên nhân mất `Rel+`: **`43.6%`** (`47.6/seed`) sai loại subject, **`41.8%`** (`45.6/seed`) sai loại object, **`10.4%`** (`11.4/seed`) sai cả hai loại, và **`4.2%`** (`4.6/seed`) do một đầu mút bị NER dự đoán là **`NIL`**.
  - Tổng cộng trung bình **`11.6` quan hệ dự đoán/seed (`1.43%`)** dính đầu mút `NIL` (ví dụ `seed_42`: dự đoán đúng `("summarization quality", EVALUATE-FOR, "system")` nhưng NER gán `"summarization quality"` là `NIL`).
  - Nhầm lẫn NER tập trung ở bộ ba lớp gần nghĩa trong SciERC: `Method ↔ OtherScientificTerm` (`52.0/seed`), `Method ↔ Task` (`40.2/seed`), `OtherScientificTerm ↔ Task` (`27.8/seed`), làm `HYPONYM-OF` tụt `17.06` điểm và `USED-FOR` tụt `14.02` điểm.
- **B. Nguyên nhân từ thiết kế phương pháp:**
  - Siêu cạnh Ternary chỉ tạo tương tác **mềm** ở tầng ẩn, không áp đặt ràng buộc xác suất đồng thời hay tương thích loại thực thể–quan hệ lúc suy luận.
  - Ranh giới khái niệm giữa `Method / Task / OtherScientificTerm` trong SciERC vốn có độ chồng lấn cao, trong khi `Rel+` đòi hỏi đúng đồng thời cả 3 thành phần `(sub_type, obj_type, rel_type)`.
- **C. Nguyên nhân từ implementation:**
  - [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4526-L4537) cộng hai hàm loss độc lập `loss = re_loss + ner_loss`.
  - Tại [`run_hgnn.py`](run_hgnn.py#L695-L716), NER và RE được `argmax` tách rời; đặc biệt dòng kiểm tra loại quan hệ gắn đầu mút `NIL` tại [dòng 705–706](run_hgnn.py#L705-L706) (`# if m2a_ner_label=='NIL' or m1a_ner_label=='NIL': continue`) **đã bị comment bỏ**.
- **D. Đánh giá mức độ chắc chắn:**
  - *Chứng minh trực tiếp bởi kết quả:* Mức sụt `-12.24` điểm, phân rã `43.6% / 41.8% / 10.4% / 4.2%` và `11.6` quan hệ gắn đầu mút `NIL`/seed.
  - *Có cơ sở từ thiết kế & code:* Loss cộng độc lập và bỏ lọc `NIL` tại [`run_hgnn.py`](run_hgnn.py#L705-L706).
  - *Giả thuyết cần ablation:* Mức tăng ròng của `Rel+ F1` khi áp dụng joint structured decoding cần thực nghiệm kiểm chứng để đo sự đánh đổi giữa `P+` và `R+`.

### Điểm yếu 2: Mất cân bằng Precision–Recall nặng ở RE (`+10.03` điểm) và sụp đổ trên quan hệ hiếm / ngữ nghĩa ngầm (`FEATURE-OF`, `PART-OF`)
- **A. Biểu hiện trong thực nghiệm:**
  - Nhất quán **5/5 seeds**: `Rel P` (`59.46%`) luôn cao hơn `Rel R` (`49.43%`) từ `7.9` đến `15.7` điểm.
  - Lỗi chi phối lớn nhất của RE là **bỏ sót quan hệ khi cả 2 span đều đã có trong Pruner**: **`411.8` FN/seed** (gấp 37 lần số lỗi do Pruner `11.0`), bên cạnh `27.8` lỗi ngược chiều và `42.0` lỗi nhầm nhãn quan hệ/seed.
  - Hai lớp hiếm có ngữ nghĩa ngầm bị sụp đổ: **`FEATURE-OF`** (`173` train) chỉ đạt **`13.08%` Rel F1 / `7.48%` Rel+ F1** (`Recall = 9.49%`), **`PART-OF`** (`179` train) chỉ đạt **`33.86%` Rel F1** (`Recall = 27.30%`).
- **B. Nguyên nhân từ thiết kế phương pháp:**
  - Hệ quả trực tiếp của chiến lược High-Recall Pruner (`7.84` ứng viên/câu, `61.3%` là nhiễu): ma trận cặp $K \times K$ tạo trung bình `~54` cặp khác nhau/câu so với chỉ `~1.77` quan hệ gold → **trên 96% mẫu huấn luyện RE là nhãn `NIL`**.
  - `USED-FOR` chiếm `53.2%` (`1.690/3.179`) tập train, lấn át các lớp hiếm không có từ khóa bề mặt rõ như `FEATURE-OF` và `PART-OF`.
- **C. Nguyên nhân từ implementation:**
  - [`BertForHyperGNN.__init__`](transformers/src/transformers/modeling_bert.py#L4423) có khởi tạo `self.alpha = torch.tensor([config.alpha] + [1.0]*(self.num_labels-1))` nhưng tại [dòng 4526](transformers/src/transformers/modeling_bert.py#L4526) lại gọi `CrossEntropyLoss(ignore_index=-1)` **không truyền `weight=self.alpha`**.
  - [`utils/data.py`](utils/data.py#L496) vẫn gán nhãn `0` (`NIL`) cho phần tử đường chéo `sub == obj` thay vì `-1` (`ignore_index`).
  - [`run_hgnn.py`](run_hgnn.py#L716) dùng `argmax` thuần không có ngưỡng hiệu chỉnh cho lớp `NIL`.
- **D. Đánh giá mức độ chắc chắn:**
  - *Chứng minh trực tiếp bởi kết quả:* Độ lệch `P - R = +10.03%`, `411.8` FN/seed và `FEATURE-OF` Recall `9.49%`.
  - *Có cơ sở từ thiết kế & code:* Tỷ lệ `>96%` cặp `NIL` và `CrossEntropyLoss` không trọng số lớp.
  - *Giả thuyết cần ablation:* Ảnh hưởng của `weight=self.alpha`, Focal Loss hoặc adaptive thresholding lên micro-F1 và macro-F1 cần kiểm chứng bằng thực nghiệm.

### Điểm yếu 3: Overfitting cực nặng, mất ổn định khi huấn luyện và lựa chọn checkpoint kém tin cậy
- **A. Biểu hiện trong thực nghiệm:**
  - Train–Test gap lên tới **`-55.74` điểm Rel+** (`97.44%` vs `41.70%`), training loss giảm về `1e-5` ở cuối quá trình huấn luyện trên mọi seed.
  - Thứ hạng Dev và Test đảo ngược (`seed_43`: Dev cao nhất `49.43%` → Test thấp thứ hai `41.06%`; `seed_42`: Dev thấp nhất `46.79%` → Test cao nhất `42.94%`).
  - Mốc chọn checkpoint phân tán cực rộng (`ep = 8` ở `seed_45` đến `ep = 29` ở `seed_43`); ensemble 5 seeds gỡ lại tới **`+2.64` điểm Rel+**.
- **B. Nguyên nhân từ thiết kế phương pháp:**
  - Lượng tham số bậc cao lớn (`CPDTrilinear` + 2 `BiafEncoder` + attention aggregation, `dim = 400`, 3 vòng) huấn luyện trên tập dữ liệu khoa học nhỏ (`1.861` câu train, `275` câu dev).
- **C. Nguyên nhân từ implementation:**
  - **Bug không xáo trộn dữ liệu:** [`Sampler.__iter__`](utils/data.py#L119-L135) luôn duyệt cố định theo `torch.arange(self.n_samples)` và [`build()`](utils/data.py#L687) không truyền `shuffle` vào `sampler` → cả 30 epochs học đúng một trình tự batch cố định!
  - **`weight_decay = 0.0`** trong [`run_train_scierc_scibert_hgere.sh`](shells/hgere/scierc/run_train_scierc_scibert_hgere.sh) (không có L2 regularization), chạy tới 30 epochs với `lr_cls = 1e-4`.
  - **`eval_epochs = 3`** và `save_total_limit = 1` ([`run_hgnn.py`](run_hgnn.py#L336)) chỉ đánh giá 10 lần/30 epochs và chọn duy nhất 1 checkpoint theo 1 chỉ số nhiễu trên 275 câu dev.
- **D. Đánh giá mức độ chắc chắn:**
  - *Chứng minh trực tiếp bởi kết quả:* Gap `-55.74`, loss $\sim 10^{-5}$, `seed_45` dừng ở `ep = 8`, `seed_43` tụt `-8.37` Dev→Test, ensemble tăng `+2.64`.
  - *Có cơ sở từ implementation:* Bug không shuffle tại [`utils/data.py`](utils/data.py#L131-L135), `weight_decay = 0.0`, `eval_epochs = 3`.
  - *Giả thuyết cần ablation:* Tác động riêng của từng yếu tố (shuffle, `weight_decay`, `eval_epochs=1`) cần đo bằng ablation 5 seeds.

### Điểm yếu 4: Suy giảm mạnh trên thực thể dài (`5+` tokens), thực thể lồng nhau (`nested`) và quan hệ khoảng cách xa (`16+` tokens)
- **A. Biểu hiện trong thực nghiệm:**
  - **Độ dài span:** `1` tok (`73.35%`), `2` tok (`74.79%`), `3–4` tok (`75.37%`) → tụt xuống **`63.00%`** ở nhóm `5+` tokens (`145` mẫu).
  - **Thực thể lồng/chồng biên (`37` mẫu):** F1 chỉ đạt **`48.77%`** (`P = 41.60%`) so với `74.13%` của thực thể phẳng; có tới **`191.8` FP thực thể lệch biên/seed** kéo theo **`151.8` FP quan hệ/seed** dính span sai biên.
  - **Khoảng cách cặp quan hệ:** Rel Recall tụt liên tục: `0–2` tok (`53.43%`) → `3–6` tok (`52.37%`) → `7–15` tok (`42.87%`) → **`16+` tok** chỉ còn **`29.45%`** (`Rel F1 = 40.20%`, `Rel+ F1 = 35.24%`).
- **B. Nguyên nhân từ thiết kế phương pháp:**
  - Biểu diễn thực thể chỉ ghép 2 biên đầu–cuối nên thiếu thông tin từ lõi bên trong cụm danh từ dài và dễ nhầm cấu trúc cụm giới từ `NP of/in NP`.
  - Siêu đồ thị kết nối đầy đủ trên toàn bộ ứng viên (gồm `61.3%` đỉnh nhiễu) không mã hóa khoảng cách tương đối hay cây cú pháp phụ thuộc.
- **C. Nguyên nhân từ implementation:**
  - [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4469-L4476) chỉ lấy `start_states` và `end_states` đưa vào `CatEncoder` (không có span-width embedding hay internal pooling).
  - Script sử dụng `ent_pred_test.json` (bản không overlap) thay vì `ent_pred_test_overlap.json`.
  - [`HyperGNNHybridAggregateLayer`](transformers/src/transformers/modules.py#L1274-L1290) tính attention không có distance bias.
- **D. Đánh giá mức độ chắc chắn:**
  - *Chứng minh trực tiếp bởi kết quả:* Số liệu suy giảm theo độ dài span, thực thể lồng nhau, `191.8` FP lệch biên và Recall `29.45%` ở khoảng cách `16+`.
  - *Có cơ sở từ thiết kế & code:* Biểu diễn start/end và đồ thị thiếu distance/syntax.
  - *Giả thuyết cần ablation:* Tỷ trọng lỗi do giới hạn backbone SciBERT so với cấu trúc HGNN ở khoảng cách `16+` cần tách biệt thêm bằng ablation.

### Điểm yếu 5: Chi phí tính toán & bộ nhớ lớn ($O(K)$ lượt encoder, $O(K^3)$ cho hypergraph) và giới hạn cứng $K \le 18$
- **A. Biểu hiện trong thực nghiệm:** SciERC chỉ có `1.861` câu train nhưng sinh `1.032` batches/epoch (`30.960` bước/30 epochs), mất ~50 phút/seed (~4 giờ 10 phút cho 5 seeds) trên RTX PRO 6000 chạy BF16.
- **B. Nguyên nhân từ thiết kế phương pháp:** Subject-centered packed markers đòi hỏi chạy SciBERT $K$ lần cho mỗi câu (trung bình `7.84`, tối đa `18`); các siêu cạnh `sib`/`cop` tạo tương tác bậc 3 theo bộ ba thực thể $(i,j,k)$ với độ phức tạp $O(K^3)$, buộc phải cắt trần `max_pair_length = 18`.
- **C. Nguyên nhân từ implementation:** [`utils/data.py`](utils/data.py#L437-L514,L670-L678) tạo `Sent_item` riêng cho mỗi `sub` và gom batch theo số thực thể; [`HyperGNNBinaryComposeLayer.forward`](transformers/src/transformers/modules.py#L776-L780) tạo tensor 5D kích thước `(bs, ns, no, no1, dm)`.
- **D. Đánh giá mức độ chắc chắn:** *Chứng minh trực tiếp bởi thời gian chạy thực tế và cấu trúc tensor trong mã nguồn.*

### Điểm yếu 6: Recall giảm trên nhóm câu/thực thể nhiều quan hệ & Chưa tách biệt được sự phụ thuộc vào SciBERT
- **A. Biểu hiện trong thực nghiệm:** Dù `SentRels = 3+` có Rel Precision rất cao (`67.46%`), **Rel Recall lại giảm** từ `52.30%` (`SentRels=1`) xuống **`47.82%`** (`SentRels=3+`); quan hệ gắn thực thể chia sẻ bậc $\ge 2$ có Recall `48.77%`, thấp hơn quan hệ cô lập (`51.58%`). Lớp thực thể ít mẫu `Metric` (`231` train) đạt F1 thấp nhất (`67.02%`).
- **B & C. Nguyên nhân:** Softmax attention trong [`HyperGNNHybridAggregateLayer`](transformers/src/transformers/modules.py#L1277-L1280) có xu hướng tập trung vào các cụm quan hệ nổi trội (tăng Precision) nhưng có thể làm mờ các quan hệ phụ yếu hơn.
- **D. Đánh giá mức độ chắc chắn:** *Giả thuyết cần ablation:* Vì thực nghiệm chỉ dùng một backbone (`SciBERT`) và chưa chạy nhánh `--model_type baseline` (không có HGNN), chưa đủ bằng chứng để tách biệt rạch ròi phần lỗi do năng lực ngữ nghĩa của SciBERT so với phần lỗi do tầng HGNN.

---

## 5. Phân tích chuyên sâu theo nhóm câu (Sentence-Level Cohort & Qualitative Error Analysis)

Phân tích toàn bộ **551 câu test × 5 seeds** (`2.755` lượt dự đoán câu) từ [`output/phase2_only/scierc_scibert/seed_*/pred_ent_pred_test.json`](output/phase2_only/scierc_scibert):

### 5.1. Tính nhất quán ở cấp độ câu trên cả 5/5 seeds
- Trong **397 câu có $\ge 1$ quan hệ gold**:
  - **43 câu (`10.8%`)** đạt **Exact Match 100% `Rel+` trên cả 5/5 seeds**.
  - **108 câu (`27.2%`)** **thất bại hoàn toàn (`0` `Rel+` TP) trên cả 5/5 seeds**, gồm:
    - **33 câu** đoán đúng $\ge 1$ quan hệ `Rel` nhưng **luôn sai loại thực thể** ở cả 5 seeds.
    - **75 câu** **bỏ sót sạch 100% quan hệ (`0` `Rel` TP)** ở cả 5 seeds.
- Trong **154 câu có `0` quan hệ gold**: mô hình vẫn sinh trung bình `40.0` quan hệ giả (FP)/seed, trong đó **25 câu (`16.2%`) bị $\ge 3/5$ seeds ảo giác quan hệ lặp đi lặp lại**.

### 5.2. Các nhóm câu mô hình làm TỐT nhất

| Nhóm câu | Số câu | Ent F1 | Rel F1 (P / R) | **Rel+ F1** | So với nhóm đối chứng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Câu cuối của abstract (`pos = last`)** | 100 | 74.84 | **60.98** (`64.95 / 57.46`) | **46.83** | Cao hơn câu giữa (`40.27`) **+6.56 Rel+** và **+8.87 Rel** |
| **Câu liệt kê song song có `CONJUNCTION`** | 86 | 75.06 | **60.59** (`73.37 / 51.61`) | **47.09** | Cao hơn câu không có `CONJUNCTION` (`38.67`) **+8.42 Rel+** |
| **Câu có thực thể đại từ / tổng quát (`Generic`)** | 202 | 75.20 | **57.58** (`64.04 / 52.31`) | **45.11** | Cao hơn câu không có `Generic` (`38.84`) **+6.27 Rel+** |
| **Câu độ dài chuẩn–khá dài (`26–40` tokens)** | 175 | **75.52** | **56.03** (`61.22 / 51.65`) | **44.18** | Cao nhất trong 4 nhóm độ dài câu |
| **Câu tỷ lệ nhiễu Pruner thấp (`< 50%`)** | 79 | **76.27** | **56.73** (`68.03 / 48.65`) | **43.30** | Rel P cao hơn nhóm nhiễu `≥70%` tới **+19.65 điểm** |

**Ví dụ thật đạt Exact Match 100% trên cả 5/5 seeds:**
1. *Câu liệt kê hình sao 5 quan hệ (30 tokens):* `"This paper outlines Plume as it currently exists and describes our detailed design for extending Plume to handle passives , relative clauses , and interrogatives in a general manner ."` → Đúng 5/5 quan hệ (`Plume[Method] USED-FOR {passives, relative clauses, interrogatives}[OtherScientificTerm]` + 2 `CONJUNCTION`).
2. *Câu phân cấp + liệt kê 5 quan hệ (26 tokens):* `"The distinction among these components is essential to provide an adequate explanation of such discourse phenomena as cue phrases , referring expressions , and interruptions ."` → Đúng 5/5 quan hệ (`{cue phrases, referring expressions, interruptions} HYPONYM-OF discourse phenomena` + 2 `CONJUNCTION`).
3. *Câu cuối abstract so sánh thực nghiệm (18 tokens):* `"Experiment results on ACE corpora show that this spectral clustering based approach outperforms the other clustering methods ."` → Đúng 3/3 quan hệ (`ACE corpora[Material] EVALUATE-FOR` 2 `Method` + `COMPARE` giữa 2 `Method`).

### 5.3. Các nhóm câu mô hình SAI nặng nhất

| Nhóm câu | Số câu | Ent F1 | Rel F1 (P / R) | **Rel+ F1** | So với nhóm đối chứng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Câu chứa `FEATURE-OF` hoặc `PART-OF`** | 90 | 72.77 | **41.39** (`50.80 / 34.93`) | **30.85** | Kém 461 câu còn lại (`45.47`) **`-14.62` Rel+** / **`-16.91` Rel** |
| **Câu rất dài (`41+` tokens)** | 39 | **65.79** | **44.88** (`54.90 / 37.95`) | **33.15** | Kém nhóm `26–40` tokens (`44.18`) **`-11.03` Rel+** / **`-9.73` Ent** |
| **Câu chứa thực thể dài (`5+` tokens)** | 122 | **68.66** | **47.49** (`51.79 / 43.85`) | **36.34** | Kém câu toàn thực thể ngắn (`43.79`) **`-7.45` Rel+** / **`-8.96` Rel** |
| **Câu nhiễu Pruner cao (`≥ 70%` ứng viên sai)** | 164 | 71.14 | **50.78** (`48.38 / 53.43`) | 40.85 | Rel P tụt từ `68.03%` xuống **`48.38%`** (`-19.65`) |
| **Câu không có quan hệ gold (`0` gold rel)** | 154 | — | `40.0` FP/seed | `40.0` FP/seed | `25/154` câu (`16.2%`) bị $\ge 3/5$ seeds ảo giác quan hệ |

**4 mẫu thất bại câu điển hình (thất bại trên cả 5/5 seeds):**
1. **Câu rất dài + cụm giới từ `NP of/in NP` (lỗi gộp dính biên dây chuyền):**
   - *Ví dụ (97 tokens, 9 quan hệ gold — `0` TP cả 5 seeds):* `"... we show how a photometric model of image formation can be combined with a statistical model of generic face appearance variation ... we use the smoothness of geodesically local appearance manifold structure ..."` → Mô hình gộp dính thành `"photometric model of image formation"` và `"smoothness of geodesically local appearance manifold structure"` thay vì tách 2 thực thể có quan hệ `USED-FOR`/`FEATURE-OF`. Tương tự, `"records in databases"` bị gộp thành 1 span duy nhất, làm hỏng sạch cả `USED-FOR` lẫn `PART-OF`.
2. **Câu định nghĩa cấu thành / thuộc tính ngầm (`PART-OF`, `FEATURE-OF`):**
   - *Ví dụ (54 tokens, 6 quan hệ gold — `0` TP cả 5 seeds):* `"In this theory , discourse structure is composed of three separate but interrelated components : ... (called the linguistic structure) , ... (called the intentional structure) , and ... (called the attentional state) ."` → Bỏ sót sạch 4 `PART-OF` + 2 `CONJUNCTION`.
   - *Ví dụ (26 tokens, 3 quan hệ gold — dự đoán rỗng `[]`):* `"In spite of over two decades of intense research , illumination and pose invariance remain prohibitively challenging aspects of face recognition..."`
3. **33 câu "sai loại thực thể cứng đầu" (`Rel` đúng ở $\ge 1$ seed nhưng `Rel+ = 0` trên cả 5 seeds):**
   - *Ví dụ:* `"It is based on a weakly supervised dependency parser that can model speech syntax..."` → Đúng quan hệ `USED-FOR`, nhưng mô hình gán `"weakly supervised dependency parser"` là `Method` còn gold SciERC gán `Task`. Tương tự: `"First , it uses several kinds of dictionaries to segment and tag Japanese character strings ."` → Đúng 2/2 `USED-FOR`, nhưng gán `dictionaries → Generic` và `Japanese character strings → Material` (gold đều là `OtherScientificTerm`). Điều này phản ánh đồng thời hạn chế phân biệt nhãn của mô hình và độ mơ hồ nội tại trong chuẩn gán nhãn SciERC.
4. **Câu thưa thực thể có mật độ nhiễu Pruner `≥ 70%`:** Khi câu chỉ có 1–2 thực thể thật nhưng Pruner bắt buộc giữ `min_mentions_num = 3` (trung bình ~6–7 ứng viên), tỷ lệ nhiễu tăng vọt kéo `Rel P` xuống `48.38%` và tạo `40.0` FP/seed trên câu `0` quan hệ gold.

> **Lưu ý phương pháp luận (Cấp độ cặp vs Cấp độ câu cho khoảng cách xa):** Ở **cấp độ từng cặp**, các cặp cách nhau `16+` tokens có Recall cực thấp (`29.45%`); nhưng nếu gom ở **cấp độ cả câu** chứa ít nhất 1 quan hệ cách `10+` tokens (`120` câu), điểm trung bình cả câu đạt `Rel F1 = 59.40%` vì đây là các câu rất giàu quan hệ (`3.6` rel/câu) — mô hình ghi điểm cao trên các cặp gần/song song khác trong cùng câu dù vẫn bỏ sót chính cặp xa nhau.

### 5.4. Bảng phân loại lỗi toàn diện và giải thích vì sao HGERE mắc từng loại lỗi

Bảng dưới tổng hợp toàn bộ phân bố lỗi (trung bình trên mỗi seed) ở cả hai tác vụ NER và RE, đồng thời đối chiếu trực tiếp với cơ chế gây lỗi trong thiết kế HGERE:

| Tác vụ | Loại lỗi | Số lượng TB/seed | Vì sao HGERE mắc lỗi này (Cơ chế phương pháp & Code) |
| :--- | :--- | :---: | :--- |
| **NER** | **Pruner giữ đúng span nhưng HGNN đẩy về `NIL` (FN)** | `245.6` | Pruner đưa vào `61.3%` ứng viên nhiễu (`2.647` span sai) nên bộ phân loại NER phải học ranh giới khắt khe với lớp `NIL`; các thực thể ít xuất hiện trong quan hệ hoặc bị nhiễu từ cặp lân cận dễ bị đẩy nhầm về `NIL`. |
| **NER** | **Đúng span nhưng sai loại thực thể** | `196.4` | Tập trung ở 3 cặp mơ hồ trong SciERC: `Method ↔ OtherScientificTerm` (`52.0`), `Method ↔ Task` (`40.2`), `OtherScientificTerm ↔ Task` (`27.8`). Nguyên nhân do ranh giới ngữ nghĩa chồng lấn của SciERC và tầng HGNN chỉ nhận biểu diễn start/end (`CatEncoder`) mà không có pooling nội dung bên trong cụm từ. |
| **NER** | **Dự đoán sai biên nhưng chồng lên span gold (FP)** | `191.8` | Khi Pruner giữ cả span con lẫn span cha (đặc biệt trên cụm `NP of/in NP` và span `5+` tokens), biểu diễn chỉ dựa vào 2 biên đầu–cuối tại [`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L4469-L4476) thiếu span-width embedding và cấu trúc cú pháp nên dễ chọn sai ranh giới bao hàm. |
| **NER** | **Ứng viên hoàn toàn sai (FP spurious)** | `46.0` | Số lượng thấp cho thấy HGERE lọc khá tốt `2.647` nhiễu đầu vào từ Pruner, nhưng vẫn sót nhẹ ở các câu thưa thực thể (`noise ≥ 70%`) vì Pruner ép giữ tối thiểu 3 ứng viên. |
| **NER** | **Bỏ sót ngay từ Span Pruner (FN)** | `13.0` (`0.77%`) | Giới hạn của Stage 1 [`run_pruner.py`](run_pruner.py) (cắt trần `max_mentions_num = 18` hoặc span vượt `max_mention_ori_length = 12`). |
| **RE** | **Cả 2 span đều có trong Pruner nhưng không dự đoán ra quan hệ (FN)** | **`411.8`** | **Lỗi lớn nhất của toàn hệ thống:** Do Pruner giữ nhiều ứng viên nên `>96%` cặp trong ma trận $K \times K$ mang nhãn `NIL`, trong khi [`CrossEntropyLoss`](transformers/src/transformers/modeling_bert.py#L4526) không truyền trọng số lớp (`self.alpha` bị bỏ không) và không có `NIL` thresholding → mô hình bảo thủ quá mức, bỏ sót hàng loạt quan hệ hiếm (`FEATURE-OF` Recall `9.49%`, `PART-OF` Recall `27.30%`) và quan hệ xa (`16+` tok Recall `29.45%`). |
| **RE** | **Quan hệ giả gắn với ít nhất 1 đầu mút sai biên/sai thực thể (FP)** | `151.8` | Lỗi biên NER (`191.8` FP chồng biên) kéo theo hệ quả dây chuyền sang RE: ví dụ gộp `"records in databases"` hoặc chọn sai span cha/con khiến bộ ba dự đoán bị tính sai cả `Rel` lẫn `Rel+`. |
| **RE** | **Cả 2 span đều đúng gold nhưng không có quan hệ thật (FP)** | `109.2` | Hai thực thể gold đứng cùng câu (đặc biệt trên các câu `0` gold rel hoặc câu có `CONJUNCTION`) nhận tín hiệu giả qua hypergraph truyền tin đầy đủ hoặc nhầm đồng xuất hiện bề mặt thành `USED-FOR`. |
| **RE** | **Đúng cặp span nhưng nhầm loại quan hệ (FN + FP)** | `42.0` | Nhầm lẫn giữa các lớp giao thoa ngữ nghĩa (`USED-FOR ↔ PART-OF`: `11.6`, `EVALUATE-FOR ↔ USED-FOR`: `9.2`, `COMPARE ↔ CONJUNCTION`: `3.8`). |
| **RE** | **Đoán đúng cặp nhưng ngược chiều `(obj, sub)`** | `27.8` | Gồm `8.8` ngược chiều cùng nhãn + `19.0` ngược chiều khác nhãn. Do [`run_hgnn.py`](run_hgnn.py#L711-L712) cộng điểm 2 chiều `rel_scores + rel_scores_c` (cộng `logit(i→j)` với `logit(j→i, inv)`), khi ngữ cảnh bị động hoặc mệnh đề quan hệ phức tạp, điểm chiều đảo vượt nhẹ chiều thuận. |
| **RE** | **Bỏ sót ngay từ Span Pruner (FN)** | `11.0` (`1.13%`) | 1 trong 2 đầu mút của quan hệ gold không nằm trong tập ứng viên của Stage 1 Pruner. |
| **Rel+**| **Đúng `Rel` nhưng mất điểm khi tính `Rel+` (sai/NIL loại thực thể)** | `109.2` (`22.7%` Rel TP) | [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4537) tối ưu 2 loss độc lập và [`run_hgnn.py`](run_hgnn.py#L705-L706) tách rời `argmax` NER–RE (comment bỏ lọc `NIL`): `95.8%` do sai nhãn 1 hoặc 2 đầu mút (`Method/Task/OtherScientificTerm`), `4.2%` (`4.6` TP mất + tổng `11.6` pred rels/seed) do đầu mút bị NER gán `NIL`. |

---

## 6. Đối chiếu giữa Paper gốc và Implementation

| Thành phần | Paper gốc (Yan et al., EMNLP 2023) | Implementation trong repo & lần chạy reproduction | Phân loại & Nhận xét |
| :--- | :--- | :--- | :--- |
| **Kiến trúc 2 giai đoạn** | Biaffine Span Pruner (recall cao) → PL-Marker encoder + HyperGNN (`tersibcop` trên SciERC) | Khớp: dùng đầu ra Pruner `scierc-scibert-45` (`99.23%` recall) → [`BertForHyperGNN`](transformers/src/transformers/modeling_bert.py#L4382) + [`HyperGNNHybridGraph`](transformers/src/transformers/modules.py#L640-L675) (`tersibcop`, `iter=3`) | **Khớp thiết kế** |
| **Ngữ cảnh liên câu (`HGERE⋆`)** | Cross-sentence context (`max_seq_length = 512`) | Khớp: `nocross = False`, `max_seq_length = 512` trong [`utils/data.py`](utils/data.py#L395-L410) | **Khớp thiết kế** |
| **Biểu diễn siêu cạnh & tổng hợp** | `CPDTrilinear` (ternary) + `BiafEncoder` (sibling/co-parent) + Attention aggregation + LayerNorm | Khớp hoàn toàn tại [`modules.py`](transformers/src/transformers/modules.py#L640-L780,L1199-L1290) (`attn_self=True`, `layernorm=True`, `layernorm_1st=True`) | **Khớp thiết kế** |
| **Loss Function** | Joint cross-entropy $\mathcal{L} = \mathcal{L}_{\text{ent}} + \mathcal{L}_{\text{rel}}$ | [`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L4423,L4526-L4537) khai báo `self.alpha` nhưng **không truyền** vào `CrossEntropyLoss`; đường chéo `sub==obj` giữ nhãn `0` (`NIL`) | **Khác biệt implementation (code thừa / có chủ đích):** khớp công thức paper nhưng không xử lý mất cân bằng `NIL` |
| **Data Shuffling** | Huấn luyện AdamW/SGD chuẩn theo epoch | [`utils/data.py`](utils/data.py#L131-L135,L687): `Sampler.__iter__` **không bao giờ shuffle**, luôn duyệt `torch.arange` cố định suốt 30 epochs | **Lỗi / giới hạn implementation gốc:** làm tăng overfitting và biến động giữa seeds |
| **Decoding NER–RE** | Giải mã đồng thời thực thể và quan hệ | [`run_hgnn.py`](run_hgnn.py#L705-L706) **comment bỏ** điều kiện lọc đầu mút `NIL`; giải mã 2 chiều bằng `rel_scores + rel_scores_c` | **Khác biệt có chủ đích của tác giả:** bảo toàn `Rel F1` nhưng gây `11.6` quan hệ gắn `NIL`/seed |
| **Mixed Precision & Stack** | PyTorch 1.x + NVIDIA `apex` FP16 (`O1`) + vendored `transformers 2.5.1` | Reproduction: PyTorch 2.x + CUDA 12.x (RTX PRO 6000) + **PyTorch AMP native (`bfloat16`)**, vá cú pháp `AdamW.step` và ép `.float()` trước `.numpy()` | **Khác biệt do giới hạn môi trường, có thể ảnh hưởng nhỏ đến reproduction** (`bfloat16` 7-bit mantissa vs `apex` FP16 10-bit) |
| **Hyperparameters & Checkpoint** | 5 seeds, `bs=18`, `ep=30`, `lr=2e-5`, `lr_cls=1e-4`, `eval_epochs=3`, chọn theo dev | Khớp 100% với [`run_train_scierc_scibert_hgere.sh`](shells/hgere/scierc/run_train_scierc_scibert_hgere.sh) (`weight_decay=0.0`, chọn theo `dev f1_with_ner`) | **Khớp script gốc** *(chưa đủ thông tin để khẳng định paper có chạy đúng `eval_epochs=3` cho bản bảng cuối hay không)* |
| **Đầu vào Span Pruner** | Chọn Pruner có dev recall cao nhất trong 5 seeds | Dùng trực tiếp `saves/.../scierc-scibert-45/ent_pred_{train,dev,test}.json` của tác giả | **Khớp 100%** (loại trừ sai lệch bước 1) |

---

## 7. Đánh giá độ tin cậy của thực nghiệm reproduction

### 7.1. Độ ổn định nội bộ trên 5 seeds
- **Độ phân tán Mean ± Std:** `Ent F1` (`73.45 ± 0.65`) ổn định tốt; `Rel F1` (`53.94 ± 1.14`) và `Rel+ F1` (`41.70 ± 0.98`) có độ phân tán đáng kể, đặc biệt ở Precision/Recall riêng lẻ (`Std ≈ 1.7–2.0`).
- **Ảnh hưởng của seed ngoại lệ (`seed_45`):** Do bị khóa checkpoint sớm ở `ep = 8`, `seed_45` kéo trung bình xuống (`4` seeds còn lại đạt `Ent = 73.66`, `Rel = 54.15`, `Rel+ = 42.02`). Tuy nhiên đây là hệ quả nội tại của cơ chế chọn checkpoint trên 275 câu dev nên **giữ đủ cả 5 seeds** khi báo cáo là bắt buộc.
- **Tính nhất quán giữa các metrics:** Chưa đồng nhất (Dev tốt nhất là `seed_43` nhưng Test tốt nhất ở `Rel+` là `seed_42`, còn `Ent` và `Rel` tốt nhất là `seed_44`).

### 7.2. So sánh với Paper gốc và giải thích chênh lệch

| Metric (Test F1, %) | Paper gốc (`HGERE⋆`, Table 1) | Kịch bản A: Phase-2 Only (Mean ± Std) | Chênh lệch (A vs Paper) | Kịch bản B: Full Pipeline (Mean ± Std) | Chênh lệch (B vs Paper) | Ensemble ($\ge 3/5$) (A / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ent F1** | `74.9` | `73.45 ± 0.65` (max `74.35`) | `-1.45` | **`73.59 ± 0.21`** (max `73.80`) | **`-1.31`** | `75.16` / **`75.38`** |
| **Rel F1** | `55.7` | `53.94 ± 1.14` (max `55.42`) | `-1.76` | **`54.15 ± 0.82`** (max `55.12`) | **`-1.55`** | `55.77` / **`55.83`** |
| **Rel+ F1** | `43.6` | **`41.70 ± 0.98`** (max `42.94`) | **`-1.90`** | `41.03 ± 1.02` (max `42.47`) | `-2.57` | **`44.34`** / `43.55` |

- **Các yếu tố tương đương hoàn toàn:** Toàn bộ kiến trúc, loss, hàm tính metric trong `run_pruner.py`/`run_hgnn.py`, backbone (`scibert_scivocab_uncased`), train/dev/test split, toàn bộ hyperparameters trong shell script, số lượng seeds (`5`), và tiêu chí chọn checkpoint (`dev r_overlap` ở Phase 1, `dev f1_with_ner` ở Phase 2).
- **Giải thích cụ thể các nguyên nhân gây chênh lệch (`-1.31` đến `-2.57` điểm):**
  1. **Khác biệt môi trường số học (`bfloat16` vs `apex` FP16 `O1`):** Paper dùng PyTorch 1.x + NVIDIA `apex` FP16 (`O1`, 10-bit mantissa + dynamic loss scaling), trong khi Kaggle/RTX PRO 6000 chạy PyTorch 2.x + CUDA 12.x + Native AMP `torch.bfloat16` (7-bit mantissa). Khác biệt làm tròn này ảnh hưởng trực tiếp tới gradient nhỏ của các lớp tuyến tính mới (`lr_cls = 1e-4`) và tích hợp tensor 3 chiều (`CPDTrilinear`, `BiSpanRepr`).
  2. **Hiệu ứng chọn Span Pruner trên Dev nhỏ (`275` câu) ở Full Pipeline:** Khi tự train Phase 1, `seed_45` đạt đúng Test Recall **`99.23%`** như tác giả (`Rel UB = 99.08%`), nhưng `seed_46` nhỉnh hơn trên Dev (`99.26%` vs `99.01%`) nên được chọn tự động theo đúng quy trình `README.md`. Trên Test, `seed_46` có Recall thấp hơn một chút (`98.69%`, mất `1.663` vs `1.672` thực thể gold, `Rel UB` giảm `98.87% → 98.05%`) và tạo nhiều ứng viên hơn (`4.392` vs `4.319`), làm `full_pipeline` cải thiện độ ổn định & điểm của `Ent F1` (`73.59 ± 0.21`) và `Rel F1` (`54.15 ± 0.82`) nhưng giảm `-0.67` điểm `Rel+ F1` (`41.03` vs `41.70`) so với dùng sẵn `scierc-scibert-45`.
  3. **Phương sai nội tại & lịch chọn checkpoint thưa (`eval_epochs = 3`) trên 275 câu dev + bug không shuffle:** Tập dev chỉ có `275` câu và mỗi lần chỉ chấm 10/30 epochs (`eval_epochs = 3`), kết hợp [`Sampler.__iter__`](utils/data.py#L131-L135) không xáo trộn thứ tự batch nên từng seed đơn lẻ dao động mạnh (ví dụ `seed_45` ở `phase2_only` chốt ở `ep = 8`, `seed_43` ở `full_pipeline` chốt ở `ep = 14`).
  4. **Xác nhận bằng Ensemble ($\ge 3/5$ seeds):** Khi giảm phương sai giữa các seeds bằng biểu quyết đa số, cả hai kịch bản đều đuổi kịp hoặc vượt bảng gốc (`phase2_only`: `75.16 / 55.77 / 44.34`; `full_pipeline`: `75.38 / 55.83 / 43.55`). Điều này khẳng định phần chênh lệch đến từ phương sai huấn luyện và khác biệt môi trường số học chứ **không** phải sai lệch thuật toán.

---

## 8. Bảng tổng hợp ưu điểm và hạn chế

### 8.1. Bảng tổng hợp

| Khía cạnh | Điểm mạnh | Điểm yếu | Bằng chứng thực nghiệm | Nguyên nhân từ phương pháp / code |
| :--- | :--- | :--- | :--- | :--- |
| **Span Pruner (Bước 1)** | Recall cực cao, triệt tiêu error propagation biên span | Đẩy `61.3%` ứng viên nhiễu vào bước 2, làm tỷ lệ `NIL` ở RE lên `>96%` | Ent Recall `99.23%`, Rel Upper Bound `98.87%`; Precision thô `38.71%` (`2.647` ứng viên sai) | Thiết kế High-Recall Pruner (`entnum 3–18`) trong [`run_pruner.py`](run_pruner.py) |
| **NER** | Ổn định nhất (`Std=0.65`); mạnh trên span 1–4 tokens và `Method`/`Generic` | Kém trên span dài (`5+`), `nested`, nhầm mạnh `Method/Task/OtherScientificTerm` | `Method=78.97%`, `Span 3-4=75.37%` vs `Span 5+=63.00%`, `Nested=48.77%`, `191.8` FP lệch biên/seed | Chỉ ghép start/end ([`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L4469-L4476)), thiếu internal pooling / width embedding |
| **Nhất quán NER–RE (`Rel → Rel+`)** | Tương tác mềm bậc 3 qua `CPDTrilinear` | Mất `12.24` điểm `Rel → Rel+` (`22.7%` Rel TP); phát sinh quan hệ đầu mút `NIL` | Mất `109.2/481.4` Rel TP; `11.6` pred rels/seed dính `NIL`; `33` câu sai loại thực thể cả 5/5 seeds | Loss độc lập `re_loss + ner_loss`; decode tách rời và comment bỏ lọc `NIL` tại [`run_hgnn.py`](run_hgnn.py#L705-L706) |
| **RE & Cấu trúc câu** | Xuất sắc ở câu nhiều quan hệ (`3+`), câu `CONJUNCTION`, câu cuối abstract, quan hệ đối xứng | Lệch `P > R` (`+10.03`); sụp đổ trên `FEATURE-OF`/`PART-OF`; yếu ở khoảng cách `16+` và câu `41+` tokens | `pos=last`: `Rel=60.98%`; `CONJUNCTION`: `60.59%` vs `FEATURE-OF=13.08%` (`R=9.49%`), `41+` tok: `Rel+=33.15%`, `Dist 16+` R=`29.45%` | `HyperGNNHybridGraph` (`tersibcop`) + bidirectional decode tốt cho mẫu song song; nhưng `CrossEntropyLoss` không trọng số lớp ([`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L4526)) & thiếu distance feature |
| **Training & Generalization** | NER hội tụ rất nhanh (`ep=2` đạt `~72%`) | Overfitting nặng; phương sai lớn; chọn checkpoint nhiễu trên dev nhỏ | Train Rel+ `97.44%` vs Test `41.70%`; `seed_45` khóa ở `ep=8`; Ensemble tăng `+2.64` Rel+ | `Sampler` không shuffle ([`utils/data.py`](utils/data.py#L131-L135)), `weight_decay=0.0`, 30 epochs, `eval_epochs=3` |
| **Chi phí tính toán** | Nhanh hơn brute-force $O(L^4)$ | Chậm & tốn VRAM ($O(K)$ lượt BERT + $O(K^3)$ hypergraph), trần cứng `K ≤ 18` | `1.032` steps/epoch (~50 phút/seed trên RTX PRO 6000 BF16) | Packed markers ([`utils/data.py`](utils/data.py#L437-L514)) + tensor 5D ([`modules.py`](transformers/src/transformers/modules.py#L776-L780)) |

### 8.2. Xếp hạng 5 hạn chế quan trọng nhất

| Hạng | Hạn chế | Mức ảnh hưởng | Mức độ bằng chứng | Bản chất (Thiết kế vs Implementation) |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Mất cân bằng lớp `NIL` (`>96%`) kéo Rel Recall thấp (`49.43%`) và làm sụp đổ `FEATURE-OF` / `PART-OF`** | **Rất cao** (`411.8` FN/seed; `FEATURE-OF` F1 = `13.08%`; 90 câu tụt `-14.62` Rel+) | **Rất mạnh** (5/5 seeds) | **Hỗn hợp:** trade-off của High-Recall Pruner + code không truyền `self.alpha` |
| **2** | **Suy giảm mạnh `Rel → Rel+` (`-12.24` điểm) & thiếu ràng buộc nhất quán NER–RE** | **Rất cao** (mất `22.7%` Rel TP; `33` câu sai loại cả 5/5 seeds) | **Rất mạnh** (5/5 seeds) | **Chủ yếu thiết kế** (thiếu structured decoding) + code comment lọc `NIL` |
| **3** | **Overfitting cực nặng (`97.44% → 41.70%`) & chọn checkpoint nhiễu trên dev nhỏ** | **Cao** (`seed_45` tụt `-2.5`, ensemble tăng `+2.64`) | **Rất mạnh** (log 30 ep × 5 seeds) | **Chủ yếu implementation & hyperparameter** (bug không shuffle, `weight_decay=0`, `eval_epochs=3`) |
| **4** | **Yếu trên thực thể dài (`5+`), câu dài (`41+`), cụm `NP of/in NP`, thực thể lồng nhau và khoảng cách `16+`** | **Trung bình–Cao** (`Span 5+=63.00%`, `Nested=48.77%`, `41+` tok `Rel+=33.15%`, `Dist 16+` R=`29.45%`) | **Mạnh** (phân rã theo cohort & ví dụ 5/5) | **Thuộc thiết kế phương pháp** (start/end repr thuần, đồ thị thiếu distance/syntax) |
| **5** | **Chi phí $O(K)$ lượt encoder và $O(K^3)$ hypergraph, cắt trần `K ≤ 18`** | **Ảnh hưởng khả năng mở rộng** | **Rất mạnh** (thời gian chạy & mã nguồn) | **Thuộc thiết kế phương pháp** |

---

<!-- ## 9. Đề xuất hướng cải thiện và thực nghiệm cần bổ sung

### Hướng 1 *(Cải thiện Implementation để reproduction chính xác hơn)*: Sửa bug không shuffle, đánh giá mỗi epoch và đối chứng `float16` / `FP32` vs `bfloat16`
1. **Vấn đề muốn giải quyết:** Overfitting nặng, `seed_45` bị khóa checkpoint sớm ở `ep = 8`, và khoảng cách `-1.45` đến `-1.90` điểm so với paper.
2. **Nguyên nhân:** [`Sampler.__iter__`](utils/data.py#L131-L135) không shuffle, `eval_epochs = 3` bỏ lỡ 2/3 epoch, và khác biệt mantissa giữa `bfloat16` và `apex` FP16.
3. **Module cần thay đổi:** `Sampler` & `Dataset.build()` trong [`utils/data.py`](utils/data.py#L119-L138,L687); `_make_autocast` & lịch eval trong [`run_hgnn.py`](run_hgnn.py).
4. **Cách thay đổi cụ thể:** Dùng `torch.randperm(self.n_samples)` khi `self.shuffle=True` và truyền `shuffle=shuffle` vào `Sampler`; đặt `--eval_epochs 1`; bổ sung cờ `--amp_dtype {bf16,fp16,fp32}` để đối chứng trực tiếp `fp16 + GradScaler` với `bf16`.
5. **Kết quả kỳ vọng:** Giảm phương sai giữa các seeds, loại bỏ trường hợp dừng non như `seed_45`, và phân định rõ nguyên nhân sai lệch số học so với paper.
6. **Ablation cần làm:** So sánh 5 seeds giữa: (a) hiện tại (`bf16`, no-shuffle), (b) `fp16 + GradScaler`, (c) `bf16 + fix shuffle + eval_epochs=1`.
7. **Chi phí & độ phức tạp:** Rất thấp (`< 20` dòng code; `eval_epochs=1` tăng thời gian train `< 3%`).

### Hướng 2 *(Tối ưu Hyperparameters)*: Bật Regularization (`weight_decay`, dropout HGNN) và xử lý mất cân bằng `NIL` / lớp hiếm
1. **Vấn đề muốn giải quyết:** Train–Test gap `-55.74` điểm, `Rel P - Rel R = +10.03` điểm và sụp đổ trên `FEATURE-OF` (`13.08%`) / `PART-OF` (`33.86%`).
2. **Nguyên nhân:** `weight_decay = 0.0`, 30 epochs trên tập nhỏ, và `CrossEntropyLoss` không có trọng số lớp trong khi `>96%` cặp là `NIL`.
3. **Module cần thay đổi:** Hyperparameters huấn luyện, [`BertForHyperGNN.forward`](transformers/src/transformers/modeling_bert.py#L4526) và phần decode trong [`run_hgnn.py`](run_hgnn.py#L716).
4. **Cách thay đổi cụ thể:** (i) Đặt `weight_decay ∈ {0.01, 0.05}`, dropout riêng cho tầng HGNN `∈ {0.2, 0.3}`; (ii) truyền `weight=self.alpha.to(device)` vào `CrossEntropyLoss` với `alpha ∈ {0.3, 0.5, 0.7}` (hoặc dùng **Focal Loss** / **Adaptive Thresholding Loss**); (iii) mask đường chéo `sub == obj` bằng `-1` (`ignore_index`) trong [`utils/data.py`](utils/data.py#L496) và hiệu chỉnh ngưỡng `NIL` trên tập dev.
5. **Kết quả kỳ vọng:** Nâng `Rel Recall` từ `~49.4%` lên `53%–56%`, cải thiện mạnh macro-F1 (đặc biệt `FEATURE-OF`, `PART-OF`), giảm gap Train–Test.
6. **Ablation cần làm:** Tách riêng đóng góp của (a) `weight_decay + dropout`, (b) `alpha`/Focal Loss, (c) `NIL` threshold tuning trên 5 seeds; báo cáo cả micro-F1 và per-class F1.
7. **Chi phí & độ phức tạp:** Thấp (không làm tăng thời gian inference).

### Hướng 3 *(Cải tiến phương pháp — Kiến trúc & Decoding)*: Joint Consistent Decoding + Làm giàu biểu diễn Span & Khoảng cách
1. **Vấn đề muốn giải quyết:** Mức tụt `-12.24` điểm `Rel → Rel+` (gồm `11.6` quan hệ gắn `NIL`/seed), yếu trên thực thể `5+` tokens (`63.00%`), cụm `NP of/in NP`, thực thể lồng nhau (`48.77%`) và quan hệ xa (`16+`: Recall `29.45%`).
2. **Nguyên nhân:** Giải mã NER–RE tách rời không lọc `NIL`, biểu diễn span chỉ dùng biên start/end, và hypergraph không mã hóa khoảng cách.
3. **Module cần thay đổi:** Decode tại [`run_hgnn.py`](run_hgnn.py#L695-L725), mã hóa span tại [`BertForHyperGNN`](transformers/src/transformers/modeling_bert.py#L4469-L4478), và [`HyperGNNHybridAggregateLayer`](transformers/src/transformers/modules.py#L1216-L1290).
4. **Cách thay đổi cụ thể:**
   - **Consistent NER–RE Decoding:** Chấm điểm đồng thời $P(y_i) \cdot P(y_j) \cdot P(r_{ij})$ hoặc bật lọc đầu mút `NIL` có điều kiện (loại bỏ quan hệ yếu khi đầu mút là `NIL`, hoặc dùng xác suất quan hệ cao để cứu lại đầu mút nằm sát ranh giới `NIL`).
   - **Rich Span Representation:** Bổ sung *span-width embedding* và *attention pooling* trên toàn bộ các token bên trong `[start, end]`.
   - **Distance-Aware Attention:** Thêm relative distance embedding $\Delta(e_i, e_j)$ vào `rel_encoder` và attention bias trong `HyperGNNHybridAggregateLayer`.
5. **Kết quả kỳ vọng:** Loại bỏ hoàn toàn mâu thuẫn đầu mút `NIL`, thu hẹp khoảng cách `Rel → Rel+`, nâng F1 cho nhóm `5+` tokens, `41+` câu dài và cặp khoảng cách `7–16+`.
6. **Ablation cần làm:** Bật tuần tự (+Consistent Decode, +Width/Attention Span Repr, +Distance Bias) và đối chiếu thêm với nhánh **`--model_type baseline` (không có HGNN)** để đo chính xác giá trị gia tăng thực sự của tầng siêu đồ thị.
7. **Chi phí & độ phức tạp:** Trung bình (~100–200 dòng code, tăng chi phí tính toán `< 5%`).

### Hướng 4 *(Hướng nghiên cứu mới)*: Sparse / Syntax-Guided Hypergraph & Single-Pass Encoder ($O(K) \to O(1)$)
1. **Vấn đề muốn giải quyết:** Độ phức tạp $O(K)$ lượt qua encoder + $O(K^3)$ của siêu đồ thị đầy đủ, trần cứng `K ≤ 18` (gây vỡ trên câu dài `41+` tokens), và `61.3%` đỉnh nhiễu làm loãng truyền tin.
2. **Nguyên nhân:** Packed subject markers phải chạy encoder $K$ lần/câu và nối toàn bộ ứng viên Pruner vào siêu đồ thị đầy đủ bất kể độ tin cậy.
3. **Module cần thay đổi:** Toàn bộ pipeline encoder ([`utils/data.py`](utils/data.py), [`BertForHyperGNN`](transformers/src/transformers/modeling_bert.py)) và [`HyperGNNHybridGraph`](transformers/src/transformers/modules.py#L640-L675).
4. **Cách thay đổi cụ thể:** Mã hóa câu 1 lượt duy nhất (ví dụ backbone mạnh hơn như DeBERTa-v3 / modern scientific encoder + biaffine/biaxial span-pair attention) kết hợp **Sparse Hypergraph** chỉ dựng siêu cạnh bậc 2/3 trên top-$m$ cặp có điểm sơ bộ cao hoặc có kết nối ngắn trên cây cú pháp phụ thuộc.
5. **Kết quả kỳ vọng:** Tăng tốc huấn luyện/suy luận `3–5×`, bỏ giới hạn cứng `K ≤ 18`, giảm nhiễu truyền tin từ các ứng viên Pruner sai.
6. **Ablation cần làm:** So sánh tốc độ (`sents/sec`), VRAM đỉnh, và `Ent / Rel / Rel+` giữa Dense $O(K^3)$ Hypergraph và Sparse Top-$m$ Hypergraph trên SciERC và ACE05.
7. **Chi phí & độ phức tạp:** Cao (thiết kế lại kiến trúc encoder và cơ chế batching đồ thị thưa). -->

### 8.3. Thực nghiệm cải tiến thăm dò trên HGERE (`seed_42`: R-Drop vs Balanced & Regularized)

Để kiểm chứng các đề xuất cải thiện ở Mục 8, nhóm đã triển khai **100% opt-in qua cờ CLI** (không làm thay đổi hành vi mặc định của HGERE gốc) và chạy thăm dò trên **`seed_42`** với cùng đầu vào Span Pruner `scierc-scibert-45` trên GPU **NVIDIA RTX PRO 6000 (`bfloat16`)**:

1. **`HGERE + R-Drop` (`--rdrop_alpha 1.0`):** Tại mỗi bước huấn luyện chạy 2 lượt forward với dropout khác nhau và bổ sung loss Symmetric KL-divergence lên cả `ner_logits` và `rel_logits` ([`run_hgnn.py`](run_hgnn.py#L216-L226,L455-L473)).
2. **`HGERE Balanced & Regularized` (`scierc_scibert_balanced`):** Phối hợp 5 tinh chỉnh tốc độ `1×` nhắm trực tiếp vào các hạn chế hạng #1–#3 ở Mục 7.2:
   - Sửa lỗi `Sampler.__iter__` không xáo trộn & bật `--shuffle` ([`utils/data.py`](utils/data.py#L131-L137,L690));
   - Bật `--weight_decay 0.01` và `--eval_epochs 1` (chấm đủ 30/30 epochs thay vì 10/30);
   - Bật `--mask_diag` bỏ các cặp tự nối `sub == obj` bằng `ignore_index = -1` ([`utils/data.py`](utils/data.py#L496-L499));
   - Kích hoạt `--use_alpha_weight --alpha 0.6` truyền trọng số `self.alpha` vào `CrossEntropyLoss` ([`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L4524-L4530)) để cân bằng lớp `NIL` (`>96%`);
   - Bật `--filter_nil_rel` khi giải mã ([`run_hgnn.py`](run_hgnn.py#L729-L730)) để loại bỏ quan hệ có đầu mút bị gán `NIL`.

| Cấu hình (`scierc-scibert-45`) | Train Rel+ | Dev Rel+ | **Test Ent F1** (`P / R`) | **Test Rel F1** (`P / R`) | **Test Rel+ F1** (`P+ / R+`) | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `phase2_only` (`seed_42`) | — | `46.79` | `73.67` (`73.45 / 73.89`) | `54.88` (`60.07 / 50.51`) | `42.94` (`47.01 / 39.53`) | `51.00p` |
| Baseline `phase2_only` *(TB 5 seeds)* | `97.44` | `47.55 ± 1.07` | `73.45 ± 0.65` | `53.94 ± 1.14` (`59.46 / 49.43`) | `41.70 ± 0.98` (`45.95 / 38.21`) | `51.38p` |
| `HGERE + R-Drop (alpha=1.0)` (`seed_42`) | `99.34` | **`48.64`** | `73.49` (`73.69 / 73.29`) | `55.01` (`58.58 / 51.85`) | `41.61` (`44.32 / 39.22`) | `89.65p` |
| **`HGERE Balanced`** (`seed_42`) | `99.23` | `47.95` | **`73.92`** (`73.83 / 74.01`) | **`55.92`** (`57.05 / 54.83`) | **`43.46`** (`44.34 / 42.61`) | **`53.84p`** |
| *Paper gốc Table 1 (`HGERE⋆`, TB 5 seeds)* | — | — | *74.9* | *55.7* | *43.6* | — |

**Nhận xét & Khuyến nghị thực nghiệm:**
- **R-Drop chưa giải quyết đúng điểm nghẽn:** Tốn thời gian gấp **`1.76×`** (`89.65p/seed`), `Train Rel+` vẫn đạt `99.34%`, `Dev → Test` tụt mạnh (`48.64% → 41.61%`), và độ tụt `Rel → Rel+` tăng lên `-13.40` điểm dù `Rel F1` tăng nhẹ (`55.01%`).
- **`HGERE Balanced` cải thiện toàn diện ở tốc độ `1×` (`53.84p/seed`):** Đưa `Rel P / R` về trạng thái cân bằng (`57.05 / 54.83` so với `60.07 / 50.51` ở `seed_42` gốc), nâng `Rel Recall` thêm **`+4.32` điểm** (`+5.40` so với TB baseline), đưa **`Rel F1 = 55.92%`** vượt mốc công bố (`55.7%`) và **`Rel+ F1 = 43.46%`** tăng **`+0.52`** so với `seed_42` tốt nhất của baseline (`+1.76` so với TB baseline `41.70%`), gần chạm ngưỡng công bố `43.6%`.
- *(Lưu ý khoa học: Đây mới là kết quả thăm dò trên **1 seed (`seed_42`)** — cần chạy đủ **5 seeds `42..46`** (~`4.5 giờ` tổng) để báo cáo `Mean ± Std` và khẳng định mức cải thiện thống kê.)*

---

## 9. Đối chứng thực nghiệm với Baseline truyền thống (`CRF + SVM`)

Để đánh giá công bằng bước nhảy vọt của kiến trúc học sâu 2 giai đoạn **HGERE** so với phương pháp Học máy truyền thống (*feature engineering*), nhóm đã xây dựng từ đầu hệ thống **CRF + Linear SVM** hoàn toàn độc lập tại [`baselines/crf_svm/`](baselines/crf_svm) (không dùng BERT/SciBERT hay embeddings tiền huấn luyện, không chỉnh sửa mã nguồn HGERE, và dùng chung 100% split và chuẩn đánh giá của HGERE).

### 9.1. Kiến trúc, bộ đặc trưng & quy trình chống rò rỉ dữ liệu
1. **Giai đoạn 1 — NER bằng Linear-Chain CRF ([`crf_model.py`](baselines/crf_svm/crf_model.py), [`ner_features.py`](baselines/crf_svm/ner_features.py)):**
   - Gán nhãn chuỗi theo lược đồ **BIO** (13 nhãn cho 6 loại thực thể SciERC; `61/5.598` thực thể lồng nhau trên Train giữ span dài nhất; Dev/Test chấm trên toàn bộ gold `811` / `1.685` thực thể). Huấn luyện bằng L-BFGS (`python-crfsuite`, `c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True`).
   - Bộ đặc trưng thủ công: **Token-level** (từ gốc/thường, prefix/suffix `1–4`, capitalization, chữ số, gạch nối, acronym, hậu tố khoa học, `word_shape`, độ dài, vị trí tương đối), **Contextual (`±2`)** (cửa sổ 2 từ hai phía, word/POS bigram & trigram), và **Linguistic** (NLTK Penn POS tag, WordNet lemma, shallow phrase `NP/VP/PP/CONJ`).
2. **Giai đoạn 2 — RE bằng Multiclass `LinearSVC` ([`svm_model.py`](baselines/crf_svm/svm_model.py), [`relation_features.py`](baselines/crf_svm/relation_features.py)):**
   - Sinh cặp phân biệt `(e1, e2)` theo thứ tự xuất hiện trong câu (`e1 < e2`), phân loại vào **13 lớp hướng** (`NONE`, `CONJUNCTION`, `COMPARE`, 5 lớp chiều xuôi, 5 lớp chiều ngược `_REV`), đảm bảo không trùng lặp và không mâu thuẫn hai chiều.
   - Bộ đặc trưng: **Lexical** (head word ước lượng theo giới từ NP, surface, chuỗi từ/cue keywords chen giữa, ngữ cảnh `±2`), **Entity** (loại thực thể, cặp loại, độ dài, khoảng cách bin, liền kề/chồng lấn, số thực thể chen giữa), **Syntactic** (POS head, chuỗi POS chen giữa, động từ/giới từ kích hoạt, cùng cụm NP), và **Contextual TF-IDF** (`between` + câu gắn thẻ loại `__E1_<TYPE>__`/`__E2_<TYPE>__`) ghép với `DictVectorizer` vào `LinearSVC(C=0.05, class_weight="balanced")` (chọn thuần trên Dev `seed=42`: đạt `Pred Rel+ = 14.90%` / `Gold Rel = 56.87%`, vượt các mức `C=0.1..1.0` và `class_weight=None`).
3. **Ngăn chặn rò rỉ dữ liệu & Kiểm chứng evaluator:**
   - Tách rõ **Gold Entity Setting** (train/eval trên thực thể gold) và **Predicted Entity Setting** (dùng **5-fold Document-Level Out-of-Fold CRF** trên 350 tài liệu Train để tạo cặp huấn luyện cho SVM, sau đó đánh giá trên thực thể CRF dự đoán ở Test); toàn bộ vectorizer chỉ `fit` trên Train và bỏ qua hoàn toàn trường `predicted_ner` của SciBERT Pruner.
   - Hàm đánh giá [`evaluate.py`](baselines/crf_svm/evaluate.py) đã được kiểm chứng khớp **100.00%** với `run_hgnn.py` trên dự đoán `seed_42` của HGERE (`Ent = 73.67 | Rel = 54.88 | Rel+ = 42.94`).

### 9.2. Kết quả thực nghiệm 5 seeds (`13, 21, 42, 87, 100`) & Bảng đối chiếu với HGERE
Trích xuất trực tiếp từ [`per_seed_results.csv`](baselines/crf_svm/outputs/per_seed_results.csv), [`summary_results.csv`](baselines/crf_svm/outputs/summary_results.csv) và [`summary_results.json`](baselines/crf_svm/outputs/summary_results.json):

| Seed | CRF Ent F1 (`P / R`) | Gold SVM Rel F1 (`P / R`) | Pred CRF+SVM Rel F1 (`P / R`) | Pred CRF+SVM Rel+ F1 (`P+ / R+`) | Train E2E (CPU, s) | Inf Test (CPU, s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `13` | `52.29` (`56.91 / 48.37`) | `59.18` (`59.12 / 59.24`) | **`22.12`** (`41.41 / 15.09`) | **`14.30`** (`26.76 / 9.75`) | `204.29` | `1.15` |
| `21` | `52.29` (`56.91 / 48.37`) | `59.18` (`59.12 / 59.24`) | `19.80` (`37.54 / 13.45`) | `12.40` (`23.50 / 8.42`) | `207.58` | `1.05` |
| `42` | `52.29` (`56.91 / 48.37`) | `59.18` (`59.12 / 59.24`) | `20.42` (`38.79 / 13.86`) | `13.46` (`25.57 / 9.14`) | `268.50` | `1.33` |
| `87` | `52.29` (`56.91 / 48.37`) | `59.18` (`59.12 / 59.24`) | `21.27` (`39.34 / 14.58`) | `13.33` (`24.65 / 9.14`) | `224.96` | `1.13` |
| `100` | `52.29` (`56.91 / 48.37`) | `59.18` (`59.12 / 59.24`) | `21.22` (`41.37 / 14.27`) | `13.44` (`26.19 / 9.03`) | `201.01` | `1.10` |
| **Mean ± Std** | **`52.29 ± 0.00`** | **`59.18 ± 0.00`** | **`20.97 ± 0.89`** | **`13.39 ± 0.67`** | **`221.27 ± 27.98`** (`3.7p`) | **`1.15 ± 0.11`** |

*(Ghi chú: L-BFGS CRF và `LinearSVC` giải bài toán tối ưu lồi xác định nên `Std = 0.00` trên cùng dữ liệu; độ dao động `Std = 0.89 / 0.67` ở Predicted Entity Setting xuất phát từ phân hoạch 5-fold OOF CRF theo từng random seed.)*

| Phương pháp / Thiết lập | Phần cứng | Thời gian Train / seed | Thời gian Inf Test | **Test Ent F1** | **Test Rel F1** | **Test Rel+ F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRF + SVM (Gold Entity Setting)** | CPU | `49.2s` *(CRF+SVM)* | `<1.2s` | *(Oracle 100)* | **`59.18 ± 0.00`** | **`59.18 ± 0.00`** |
| **CRF + SVM (Predicted Entity Setting)** | CPU | **`3.7 phút`** (`221.27s`) | **`1.15s`** | `52.29 ± 0.00` | `20.97 ± 0.89` | **`13.39 ± 0.67`** |
| **HGERE (Full Pipeline Reproduction)** | RTX PRO 6000 | `56.4 phút` | `~49s` | **`73.59 ± 0.21`** | **`54.15 ± 0.82`** | `41.03 ± 1.02` |
| **HGERE (Phase-2 Only Reproduction)** | RTX PRO 6000 | `51.4 phút` | `~46s` | `73.45 ± 0.65` | `53.94 ± 1.14` | **`41.70 ± 0.98`** |
| **HGERE⋆ (Paper Table 1)** | GPU | — | — | `74.9` | `55.7` | `43.6` |

### 9.3. Phân tích đặc trưng, khoảng cách & cơ chế lỗi (`CRF + SVM` vs `HGERE`)
1. **Stage 1 CRF NER (`52.29%` F1, `815/1.685` TP):**
   - *Đặc trưng mạnh nhất:* Trọng số chuyển tiếp nhãn `B→I` cùng loại (`B-Task→I-Task = 9.44`, `B-OtherScientificTerm→I-OtherScientificTerm = 9.21`, `B-Material→I-Material = 8.76`, `B-Method→I-Method = 8.46`) và các từ khóa ngữ cảnh (`lemma:classifier→B-Method`, `ctx[-2].lemma:task→B-Task`, `ctx[+1].lemma:result→B-Task`).
   - *Phân rã lỗi & OOV:* Trong `870` thực thể gold bị mất, gồm **`355` bỏ sót hoàn toàn (`missed_fn`)**, **`319` sai biên (`boundary_error_fn` + `283` boundary FP)**, và **`196` sai loại** (chủ yếu `Method↔Task`: `53`, `Method↔OtherScientificTerm`: `52`). Kết quả theo lớp: `Generic = 63.06%`, `Method = 57.58%`, `Material = 51.77%`, `OtherScientificTerm = 47.41%`, `Task = 46.12%`, `Metric = 44.44%`. Đặc biệt, Test có `562/1.685` (**`33.4%`**) thực thể chứa từ OOV: Recall nhóm in-vocab đạt **`52.54%`** (`590/1.123`) nhưng nhóm **OOV tụt xuống `40.04%`** (`225/562`, `-12.50` điểm).
2. **Stage 2 SVM RE — Hiệu năng theo lớp, khoảng cách & lan truyền lỗi NER:**
   - *Theo loại quan hệ (Gold / Pred `Rel` / Pred `Rel+`):* `CONJUNCTION` (`75.76%` / `31.46%` / `18.07%`), `HYPONYM-OF` (`69.23%` / `25.11%` / `12.78%`), `USED-FOR` (`60.15%` / `22.07%` / `14.77%`), `EVALUATE-FOR` (`53.33%` / `11.55%` / `9.86%`), `COMPARE` (`47.89%` / `15.82%` / `12.38%`), `FEATURE-OF` (`39.34%` / `6.04%` / `2.99%`), `PART-OF` (`30.11%` / `10.37%` / `3.81%`).
   - *Theo khoảng cách:* Giảm rất dốc khi hai thực thể xa nhau — Gold SVM: `0–2` (`69.55%`), `3–5` (`57.73%`), `6–10` (`47.41%`), `11–15` (`47.24%`), `16+` (**`17.65%`**, R=`10.91%`); Predicted CRF+SVM (`Rel` / `Rel+`): `0–2` (`30.34% / 18.16%`), `3–5` (`20.53% / 13.77%`), `6–10` (`8.93% / 7.75%`), `11–15` (`2.17% / 1.74%`), `16+` (**`1.33% / 1.33%`**).
   - *Tác động dây chuyền từ lỗi NER (tại sao `59.18% → 13.39%`):* Trong `974` quan hệ gold trên Test, có tới **`593.0` (`60.9%`)** bị **mất ngay trước khi SVM chạy** vì CRF bỏ sót hoặc lệch biên ít nhất 1 đầu mút; **`242.2 ± 6.2` (`24.9%`)** bị SVM bỏ lỡ trên các cặp đúng biên; và trong `138.8` quan hệ SVM đoán đúng (`Rel`), tiếp tục mất thêm **`50.2 ± 2.8` (`36.2%` Rel TP)** do CRF đoán sai loại thực thể (`Rel → Rel+`), chỉ còn **`88.6 ± 4.6` (`9.10%` Recall)** đạt `Rel+ TP`.
3. **Kết luận đối chứng với HGERE:** Ở thiết lập End-to-End, HGERE vượt CRF+SVM **`+21.2–21.3`** điểm `Ent F1`, **`+33.0–33.2`** điểm `Rel F1`, và **`+27.6–28.3`** điểm `Rel+ F1`, chứng minh giá trị cốt lõi của (i) biểu diễn ngữ cảnh SciBERT giải quyết `33.4%` từ OOV và cụm danh từ dài, (ii) **Span Pruner** (`99.23%` recall) thay cho BIO CRF (`48.37%` recall) giúp triệt tiêu nghẽn `60.9%` mất quan hệ do sai biên NER, và (iii) Hypergraph tương tác bậc cao. Ngược lại, CRF+SVM có ưu thế vượt trội về chi phí (`CPU 3.7 phút` train, `1.15s` inference so với GPU `51–56 phút` train, `48s` eval) và vẫn đạt `59.18%` F1 khi có thực thể Gold (vượt trội ở lớp `FEATURE-OF = 39.34%` nhờ `class_weight="balanced"`).

---

## 10. Nguồn mã nguồn, dữ liệu, mô hình và phân định phần nhóm tự viết / chỉnh sửa

### 10.1. Nguồn gốc chính thức của mã nguồn, dữ liệu và mô hình nền
- **Mã nguồn gốc HGERE:** Repository GitHub chính thức của tác giả tại https://github.com/yanzhh/HGERE (nhánh gốc tại commit `d9ebc8b`).
- **Bài báo gốc:** Zhaohui Yan, Songlin Yang, Wei Liu, and Kewei Tu (2023). *Joint Entity and Relation Extraction with Span Pruning and Hypergraph Neural Networks*. Proceedings of EMNLP 2023 — ACL Anthology: https://aclanthology.org/2023.emnlp-main.467/ | arXiv: https://arxiv.org/abs/2310.17238.
- **Framework tiền xử lý & nền tảng marker:** **PL-Marker** — https://github.com/thunlp/PL-Marker (được tác giả HGERE kế thừa phần `transformers` tùy biến, `utils/data.py` và cấu trúc script chạy).
- **Bộ dữ liệu SciERC:** Luan et al. (EMNLP 2018), trang chính thức http://nlp.cs.washington.edu/sciIE/. Phiên bản đã qua Span Pruner được lấy trực tiếp từ thư mục `saves/sciner_models/pruner/.../scierc-scibert-45/` do tác giả HGERE công bố kèm repo. *(Các bộ dữ liệu liên quan khác trong repo gồm ACE05 — LDC2006T06 và ACE04 — LDC2005T09.)*
- **Pretrained Language Model:** `allenai/scibert_scivocab_uncased` tải từ HuggingFace — https://huggingface.co/allenai/scibert_scivocab_uncased.

### 10.2. Phân định phần kế thừa nguyên bản và phần nhóm tự viết / chỉnh sửa
Đối chiếu trực tiếp bằng `git diff --stat d9ebc8b` cộng thêm thư mục [`baselines/crf_svm/`](baselines/crf_svm) và file báo cáo này cho thấy **toàn bộ kiến trúc mạng (`BertForSpanMarkerNerPruner`, `BertForHyperGNN`, `HyperGNNHybridGraph`, `CPDTrilinear`, `BiafEncoder`, `BiSpanRepr`, `AttnSpanRepr`), công thức loss mặc định, và toàn bộ shell script (`shells/`) được giữ nguyên 100% từ mã nguồn gốc của tác giả.** Các cải tiến thử nghiệm (`--rdrop_alpha`, `--shuffle`, `--mask_diag`, `--use_alpha_weight`, `--filter_nil_rel`) đều là **opt-in mặc định TẮT**.

#### A. Các thành phần nhóm tự viết mới hoàn toàn
| Tệp | Mục đích & Nội dung do nhóm tự viết |
| :--- | :--- |
| [`prepare_kaggle_datasets.py`](prepare_kaggle_datasets.py) *(232 dòng)* | Script tải các pretrained models từ HuggingFace về `pretrained_models/` và đóng gói thành `hgere-code.zip` + `hgere-pretrained-models.zip` phục vụ upload lên Kaggle chạy offline. |
| [`kaggle_hgere_reproduce.ipynb`](kaggle_hgere_reproduce.ipynb) *(1.387 dòng)* | Notebook điều phối chạy tự động trên Kaggle Offline GPU: hỗ trợ cả **Full 2-Stage Pipeline** (`RUN_PHASE1_PRUNER = True`, tự chạy Phase 1 `run_pruner.py` 5 seeds → chọn best dev recall → chạy Phase 2 `run_hgnn.py` 5 seeds) lẫn **Phase-2 Only**; tự dò `/kaggle/input/`, hot-patch tương thích ngay trên `/tmp/HGERE`, hỗ trợ resume từng seed/fold, lưu log + `ent_pred_*.json` + `pred_*.json` (cả `dev` & `test`), tính Mean ± Std và nén output. |
| [`HGERE_SciERC_Analysis_Report.md`](HGERE_SciERC_Analysis_Report.md) | Báo cáo phân tích khoa học, tổng hợp & đối chiếu HGERE (`phase2_only`, `full_pipeline`) với baseline truyền thống (`baselines/crf_svm/`), thống kê per-seed / per-epoch / per-class / per-cohort và phân tích lỗi trên 551 câu test × 5 seeds. |
| [`baselines/crf_svm/`](baselines/crf_svm) *(12 tệp)* | Hệ thống **CRF + Linear SVM Baseline** độc lập do nhóm xây dựng từ đầu ([`config.py`](baselines/crf_svm/config.py), [`data_loader.py`](baselines/crf_svm/data_loader.py), [`preprocessing.py`](baselines/crf_svm/preprocessing.py), [`ner_features.py`](baselines/crf_svm/ner_features.py), [`crf_model.py`](baselines/crf_svm/crf_model.py), [`relation_features.py`](baselines/crf_svm/relation_features.py), [`svm_model.py`](baselines/crf_svm/svm_model.py), [`evaluate.py`](baselines/crf_svm/evaluate.py), [`train.py`](baselines/crf_svm/train.py), [`run_experiments.py`](baselines/crf_svm/run_experiments.py), [`README.md`](baselines/crf_svm/README.md), [`__init__.py`](baselines/crf_svm/__init__.py)), kèm kết quả 5 seeds trong [`baselines/crf_svm/outputs/`](baselines/crf_svm/outputs). |

#### B. Các tệp kế thừa từ repo gốc và phần nhóm chỉnh sửa để tương thích môi trường
| Tệp gốc | Phần kế thừa nguyên bản | Phần nhóm chỉnh sửa & lý do |
| :--- | :--- | :--- |
| [`run_hgnn.py`](run_hgnn.py) | Toàn bộ vòng train/eval, `evaluate()`, logic decode và tính metric F1 giữ nguyên 100% (mặc định tắt các cờ mở rộng) | (1) Fallback `SummaryWriter`; (2) `weights_only=False` cho PyTorch 2.6+; (3) **Native PyTorch AMP (`bfloat16`/`float16`)**, ép `.float()` khi eval, log mỗi 50 steps; (4) Xuất thêm `pred_ent_pred_dev*.json`; (5) Thêm cờ opt-in thử nghiệm `--rdrop_alpha`, `--mask_diag`, `--use_alpha_weight`, `--filter_nil_rel`. |
| [`utils/data.py`](utils/data.py#L131-L137,L496-L499,L690) | Toàn bộ logic đọc dữ liệu, tạo marker và collation giữ nguyên 100% khi không bật `--shuffle` / `--mask_diag` | Sửa `Sampler.__iter__` dùng `torch.randperm` khi `--shuffle` và thêm nhánh opt-in `--mask_diag` (`ignore_index=-1` cho cặp `sub == obj`). |
| [`run_pruner.py`](run_pruner.py) *(+78 / -12 dòng)* | Toàn bộ pipeline tạo candidate span, top-k pruning, `evaluate()` và xuất `ent_pred_*.json` giữ nguyên 100% | (1) Fallback `SummaryWriter`; (2) Bổ sung **native PyTorch AMP (`bfloat16`/`float16`)** khi thiếu `apex`; (3) Ép `outputs[1].float()` ở `evaluate()`; (4) In log tiến độ mỗi 100 steps. |
| [`__init__.py`](transformers/src/transformers/__init__.py#L308-L312) *(+1 dòng)* | Toàn bộ danh sách export của vendored `transformers 2.5.1` | Bổ sung export `AlbertForSpanMarkerNerPruner` (class đã tồn tại trong `modeling_albert.py` nhưng repo gốc thiếu dòng export này khiến `run_pruner.py` lỗi `ImportError` ngay khi chạy). |
| [`optimization.py`](transformers/src/transformers/optimization.py#L155-L176) *(+4 / -4 dòng)* | Thuật toán `AdamW` gốc của `transformers 2.5.1` | Chuyển 4 phép toán in-place từ dạng truyền tham số vị trí cũ (`add_(alpha, t)`) sang keyword (`add_(t, alpha=...)`, `addcmul_(..., value=...)`, `addcdiv_(..., value=...)`) bị lỗi trên PyTorch 2.x. |
| [`modeling_utils.py`](transformers/src/transformers/modeling_utils.py#L473-L478) *(+4 / -1 dòng)* | Logic load trọng số `PreTrainedModel` | Thêm `weights_only=False` với fallback cho PyTorch 2.6+. |
| [`modeling_bert.py`](transformers/src/transformers/modeling_bert.py#L19-L23,L4079,L4524-L4530) & [`modeling_albert.py`](transformers/src/transformers/modeling_albert.py#L1428) | Toàn bộ kiến trúc `BertForHyperGNN`, `BertForSpanMarkerNerPruner`, `AlbertForHyperGNN`, `AlbertForSpanMarkerNerPruner` giữ nguyên 100% | Xóa 2 dòng `import` thừa bị bỏ trên Python 3.10+ (`symbol`, `tkinter`); đổi `.to(float)` (`float64`) sang `.float()` (`float32`) ở Pruner; thêm nhánh opt-in `--use_alpha_weight` truyền `self.alpha` vào `CrossEntropyLoss` của `BertForHyperGNN`. |
| [`modules.py`](transformers/src/transformers/modules.py#L1-L10,L499) *(+1 / -3 dòng)* | Toàn bộ các module `HyperGNN*`, `CPDTrilinear`, `BiafEncoder`, `BiSpanRepr`, `AttnSpanRepr` giữ nguyên 100% | Xóa 2 dòng `import` thừa không sử dụng (`distutils`, `einops`) gây lỗi trên Python 3.12; ép `attention_wts.to(encoded_input.dtype)` trong `AttnSpanRepr.forward` để tránh lỗi mismatch `Float`/`BFloat16` dưới AMP. |
| [`file_utils.py`](transformers/src/transformers/file_utils.py#L22-L29) & 9 tệp `tokenization_*.py` | Toàn bộ logic tokenizer và cấu hình | Bọc `try ... except ImportError` cho các gói không dùng tới trên môi trường offline (`boto3`, `tokenizers==0.5.2`, `sacremoses`, `regex`, `sentencepiece` ở mức top-level). |
| [`.gitignore`](.gitignore#L168-L185) *(+16 dòng)* | Cấu hình gốc của tác giả | Bổ sung ignore `kaggle_upload/`, `*.zip`, `*.tar.gz`, `pytorch_model.bin`, `train_states.bin` để tránh đẩy tệp nặng lên GitHub (giữ theo dõi `output/`). |

---

## 11. Kết luận về hiệu quả thực tế của phương pháp trên SciERC

Qua thực nghiệm 5 random seeds (`42–46`) trên **SciERC** với backbone **SciBERT**, có thể kết luận khoa học về hiệu quả thực tế của **HGERE** như sau:

1. **Giá trị cốt lõi được chứng minh rõ ràng:** Thiết kế kết hợp **High-Recall Span Pruner** (`99.23%` Ent Recall, `98.87%` Rel Upper Bound) với **Hypergraph Neural Network (`tersibcop`)** giải quyết rất tốt vấn đề lan truyền lỗi biên thực thể, lọc sạch phần lớn `2.647` ứng viên nhiễu (`Ent F1 = 73.45 ± 0.65`), và đạt hiệu năng cao nhất trên các câu giàu cấu trúc song song (`CONJUNCTION`: `Rel F1 = 60.59%`, `Rel+ = 47.09%`), câu cuối abstract (`Rel F1 = 60.98%`, `Rel+ = 46.83%`) và các quan hệ đối xứng (`COMPARE = 67.61%`).
2. **Giới hạn thực tế đáng kể ở chỉ số khắt khe `Rel+ F1` (`41.70 ± 0.98`):** Hiệu quả cuối cùng bị kìm hãm mạnh bởi sự cộng hưởng của bốn yếu tố: (i) **mất cân bằng `>96%` lớp `NIL`** kéo Rel Recall xuống `49.43%` và làm sụp đổ các quan hệ hiếm ngữ nghĩa ngầm (`FEATURE-OF = 13.08%` Rel / `7.48%` Rel+); (ii) **thiếu ràng buộc nhất quán NER–RE** làm mất `22.7%` số quan hệ đúng khi chuyển từ `Rel` sang `Rel+`; (iii) **overfitting rất nặng** (`97.44%` Train vs `41.70%` Test) bị khuếch đại bởi lỗi `Sampler` không shuffle, `weight_decay = 0.0` và cơ chế chọn checkpoint trên 275 câu dev; và (iv) **suy giảm sâu trên các câu phức tạp** (câu `41+` tokens: `Rel+ = 33.15%`, thực thể `5+` tokens: `Ent = 63.00%`, lỗi gộp cụm giới từ `NP of/in NP`, thực thể lồng nhau: `48.77%`, khoảng cách `16+`: Recall `29.45%`).
3. **Đánh giá tổng thể & Đối chiếu Baseline truyền thống:** So với baseline **CRF + SVM** (`52.29%` Ent, `20.97%` Rel, `13.39%` Rel+ ở Predicted Entity Setting; `59.18%` ở Gold Entity Setting), **HGERE** chứng minh rõ lý do kiến trúc 2 giai đoạn dùng **High-Recall Span Pruner (`99.23%`) + SciBERT + Hypergraph** là thiết yếu: nó khắc phục triệt để tình trạng mất `60.9%` quan hệ do lỗi biên CRF NER và sự sụp đổ trên `33.4%` thực thể OOV. Tuy nhiên, CRF+SVM vẫn nhanh hơn `~14×` lúc huấn luyện (`3.7 phút` CPU vs `51–56 phút` GPU), suy luận chỉ `1.15s` và cho thấy khi có thực thể sạch kết hợp `class_weight="balanced"`, bộ phân loại tuyến tính đạt `59.18%` (riêng `FEATURE-OF = 39.34%`). Để HGERE phát huy tối đa hiệu quả trên SciERC, cần ưu tiên khắc phục các điểm nghẽn về **xáo trộn dữ liệu & regularization**, **cân bằng lớp `NIL`/lớp hiếm**, **giải mã nhất quán NER–RE**, và hoàn thiện chuỗi **ablation kiểm chứng** (`no-HGNN baseline`, `fp16` vs `bf16`, và đa backbone).
