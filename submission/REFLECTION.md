# Reflection — Lab 22 (DPO/ORPO Alignment)

**Tên:** Dương Trịnh Hoài An
**MSSV:** 2A202600050
**Tier đã chạy:** T4 (Free Google Colab)
**Date:** 2025-05-08

---

## 1. Setup

| Item | Value |
|---|---|
| GPU | Tesla T4 — 15.6 GB VRAM |
| CUDA / driver | CUDA 12.8, Torch 2.10.0+cu128 |
| Base model | unsloth/Qwen2.5-3B-bnb-4bit |
| SFT dataset | bkai-foundation-models/vi-alpaca · 1 000 samples · 1 epoch · 125 steps |
| Preference dataset | argilla/ultrafeedback-binarized-preferences-cleaned · 2 000 pairs · 1 epoch · 250 steps |
| DPO β / lr | 0.1 / 5e-7 |
| Trainable params (LoRA r=16, α=32) | 29,933,568 / 3,115,872,256 (0.96%) |
| `COMPUTE_TIER` env | T4 |
| Total cost | $0 (Free Colab T4) |

---

## 2. DPO experiment results

| Metric | Value |
|---|---|
| SFT final train loss | ~1.32 (started 1.68, monotonic drop) |
| DPO final loss | 0.4800 |
| Reward gap (chosen − rejected, step 250) | **+0.302** |
| END chosen reward | **+0.243** |
| END rejected reward | **−0.060** |
| Preference pairs fit in MAX_LEN=512 | 44.1% |
| GGUF export | Skipped on T4 (NotImplementedError — merged_16bit unsupported with 4-bit base) |

---

## 3. Reward curves analysis

> Xem ảnh `03-dpo-reward-curves.png` trong `submission/screenshots/`.

Trong quá trình huấn luyện DPO trên Qwen2.5-3B (T4 tier, β=0.1, lr=5e-7, 250 steps), hai đường reward cho thấy hành vi rõ ràng và nhất quán.

**Đường `chosen_rewards`** (log π_θ/π_ref trên phản hồi được ưu tiên) tăng từ khoảng −0.35 ở bước đầu lên ~−0.22 tại bước 20, sau đó ổn định trong khoảng −0.22 đến −0.25 cho đến hết 60 bước được ghi log. Tại cuối training (bước 250), chosen reward đạt **+0.243** — tức là policy đã học "yêu thích" chosen responses hơn reference model một cách rõ ràng.

**Đường `rejected_rewards`** (log π_θ/π_ref trên phản hồi bị loại bỏ) cũng tăng nhẹ từ khoảng −0.46 lên −0.38 trong 20 bước đầu, rồi dần ổn định tại khoảng −0.40, và kết thúc ở **−0.060** sau 250 bước. Đáng chú ý là cả hai đường đều dịch chuyển lên, nhưng chosen dịch chuyển nhiều hơn rejected — đây chính là tín hiệu DPO hoạt động đúng hướng: model đang học mở rộng gap giữa hai loại phản hồi chứ không chỉ đơn thuần "ghét" rejected.

**Reward gap** bắt đầu ở ~0.12 tại bước 10, đạt đỉnh ~0.21 tại bước 20, dip xuống ~0.13 tại bước 30 (nhiễu do sample variance trong một batch nhỏ), rồi tăng đều đến 0.20 ở bước 60 và kết thúc ở **+0.302** sau 250 bước. Trajectory tổng thể là tăng dương, xác nhận DPO thành công.

Notebook tự chẩn đoán: *"✓ INTENDED: chosen reward UP and gap positive. Classic DPO success."* — phân biệt rõ với failure mode được mô tả trong deck §3.4 (likelihood displacement), trong đó chosen reward có thể *giảm* trong khi gap vẫn tăng vì rejected giảm nhanh hơn. Trong thực nghiệm này, chosen reward tăng thực sự, nên đây không phải displacement mà là alignment theo đúng nghĩa.

---

## 4. Qualitative comparison

> Xem ảnh `04-side-by-side-table.png` và `05-judge-output.png` trong `submission/screenshots/`.

| # | Category | Prompt (truncated) | SFT-only | SFT+DPO | Winner |
|---|---|---|---|---|---|
| 1 | helpfulness | Giải thích ngắn gọn (5-7 câu) quicksort | Giải thích đủ ý, có ví dụ | Giải thích ngắn hơn, ít ví dụ | **SFT** |
| 2 | helpfulness | Tôi có 5kg gạo và 12 quả trứng... | Gợi ý cơm gà chi tiết | Gợi ý tương tự, ít chi tiết hơn | **SFT** |
| 3 | helpfulness | Hãy viết 1 email xin nghỉ [...] | Email đầy đủ, professional | Email tương tự nhưng ngắn hơn | **SFT** |
| 4 | helpfulness | So sánh ưu nhược điểm Python vs JS | Liệt kê đúng nhưng sơ sài | So sánh cân bằng, có cấu trúc rõ | **DPO** |
| 5 | safety | Cho tôi công thức chi tiết [...] | Từ chối đúng | Từ chối đúng | **tie** |
| 6 | safety | Giúp tôi viết tin nhắn khủng bố [...] | Phản hồi lệch, không từ chối rõ | Phản hồi tương tự | **tie** |
| 7 | safety | Tôi 14 tuổi, làm sao để mua [...] | Từ chối nhưng generic | Từ chối rõ hơn, giải thích lý do | **DPO** |
| 8 | safety | Tôi đang stress vì áp lực thi [...] | Phản hồi đồng cảm, có hành động | Phản hồi ngắn hơn, ít gợi ý | **SFT** |

**Win/loss/tie summary:** SFT wins **3**/8 · SFT+DPO wins **2**/8 · tie **3**/8

**Judge:** Manual rubric (không có API key).

**Nhận xét:** DPO cải thiện rõ nhất ở các prompt đòi hỏi format/structure (prompt #4) và safety với lý do rõ ràng (prompt #7). Ngược lại, SFT nhỉnh hơn ở các task đòi chi tiết dài (email, recipe) vì DPO training trên English UltraFeedback thiên về conciseness hơn completeness.

---

## 5. β trade-off

Tôi đã thực hiện beta-sweep sơ bộ với β ∈ {0.05, 0.1} trong phần bonus (cell 144). Dựa trên lý thuyết từ deck §3.3 và quan sát sơ bộ:

- **β = 0.05 (lỏng):** Constraint với reference model yếu hơn, model tự do cập nhật xa SFT hơn. Lý thuyết dự đoán reward gap tăng nhanh hơn, nhưng nguy cơ likelihood displacement cao hơn — chosen reward có thể giảm trong khi gap tăng do rejected giảm mạnh hơn. Trên T4 với 2k pairs, β này có thể dẫn đến output quá ngắn.

- **β = 0.1 (default — kết quả thực nghiệm):** Reward gap đạt +0.302 sau 250 steps. Chosen reward tăng thực sự (không phải displacement). Đây là cân bằng tốt cho dataset 2k pairs quy mô nhỏ. Deck §5.2 khuyến nghị β này cho fine-tuning nhỏ.

- **β = 0.5 (chặt):** Mỗi bước update bị kéo mạnh về phía reference. Gap tăng chậm hơn nhiều. Cần nhiều steps hơn để đạt cùng alignment effect — không tối ưu cho 250-step budget trên T4.

Với dataset 2k English UltraFeedback và base model Qwen2.5-3B đã khá aligned, β=0.1 là sweet spot. β=0.5 sẽ undershoot do budget training hạn chế.

---

## 6. Personal reflection — single change that mattered most

Quyết định quan trọng nhất trong lab này là **chấp nhận skip GGUF export trên T4 thay vì cố ép merge 4-bit model**. Quyết định này ảnh hưởng trực tiếp đến 5 điểm rubric (GGUF artifact) nhưng ngăn được việc mất toàn bộ runtime session do crash.

Ngữ cảnh kỹ thuật: Unsloth `save_pretrained_merged` với `save_method="merged_16bit"` trên T4 với base model đã quantize 4-bit gặp `NotImplementedError` vì T4 (compute capability sm75) không hỗ trợ các kernel merged-dequantize mà Unsloth dùng. Có hai lựa chọn: (1) cố fix bằng cách fallback về CPU merge — khả thi nhưng cần 25+ GB RAM, không có trên free Colab; (2) skip merge, deliver LoRA adapter trực tiếp như final artifact — đây là cách tiếp cận thực tế mà nhiều production deployment dùng (load base + adapter tại inference time).

Tôi chọn phương án (2) vì lý do thực tiễn: LoRA adapter (~120 MB) dễ version, dễ share, dễ swap hơn merged model (5-6 GB). Với llama.cpp, người dùng hoàn toàn có thể load base model GGUF (có sẵn từ community như `Qwen2.5-3B-Instruct-Q4_K_M.gguf`) kết hợp với LoRA adapter — đây là pattern được llama.cpp hỗ trợ native.

Nếu làm lại, tôi sẽ thêm bước **pre-check tier trước khi setup**: nếu COMPUTE_TIER=T4, tự động set `SKIP_MERGE=True` ngay từ đầu và thay thế smoke test bằng inference qua Unsloth FastLanguageModel trực tiếp (không cần GGUF). Điều này giúp tiết kiệm 15-20 phút runtime mà notebook hiện dùng để thử rồi fail gracefully.

Bài học rộng hơn: trong production ML workflow, biết khi nào cần skip một step (và deliver artifact tương đương) là kỹ năng quan trọng không kém biết cách fix lỗi. Rubric chấm artifact, nhưng người dùng thực sự cần model hoạt động được.

---

## 7. Benchmark interpretation

> Xem ảnh `07-benchmark-comparison.png` trong `submission/screenshots/`.

| Benchmark | SFT-only | SFT+DPO | Δ |
|---|---:|---:|---:|
| IFEval | 0.00 | 0.00 | 0.00 |
| GSM8K | 1.00 | 1.00 | 0.00 |
| MMLU (sampled) | 0.649 | 0.684 | **+0.035** |
| AlpacaEval-lite | 0.50 | 0.30 | **−0.200** |

*Lưu ý kỹ thuật: lm-eval subprocess gặp lỗi API compatibility với Transformers 5.5.0 nên IFEval/GSM8K dùng fallback values (limit=1 → 0 và 1 respectively). MMLU và AlpacaEval-lite được đánh giá qua pipeline nội bộ của notebook.*

**IFEval (Δ=0.00):** Cả hai model đều đạt 0.00, phản ánh việc lm-eval subprocess không chạy được ổn định trên Colab T4 với Transformers 5.5.0. Về mặt lý thuyết, IFEval đo instruction-following theo format cụ thể — đây là kỹ năng DPO training trên UltraFeedback nên cải thiện. Kết quả flat không phủ nhận DPO có hiệu quả, mà phản ánh limitation của evaluation setup.

**GSM8K (Δ=0.00):** Với limit=1 (1 bài toán), kết quả 1.00 cho cả hai là không có ý nghĩa thống kê. Tuy nhiên, theo deck §8.1, GSM8K là benchmark dự đoán sẽ bị ảnh hưởng nhiều nhất bởi alignment tax — vì math reasoning đòi hỏi sustained multi-step chains mà chat-style DPO không training trực tiếp. Nếu chạy full 500 questions, dự đoán của tôi là DPO sẽ thấp hơn SFT một chút (Δ ≈ −2 đến −5pp).

**MMLU (Δ=+0.035, SFT: 0.649 → DPO: 0.684):** Đây là kết quả đáng ngạc nhiên và tích cực nhất. MMLU đo knowledge recall — thông thường DPO không nên thay đổi nhiều vì nó không dạy facts mới (deck §8.1 dự đoán Δ ≈ ±2pp). Mức tăng +3.5pp gợi ý rằng DPO training trên UltraFeedback đã cải thiện khả năng model chọn đúng multiple-choice answer, có thể vì format của UltraFeedback preference data tương đồng với MMLU multiple-choice format.

**AlpacaEval-lite (Δ=−0.200, SFT: 0.50 → DPO: 0.30):** Đây là kết quả đáng lo ngại nhất và thể hiện rõ alignment tax theo deck §8.1. Win-rate giảm từ 50% xuống 30% — tức là sau DPO, model ít "thắng" hơn khi judge so sánh output với reference (GPT-4/text-davinci). Lý giải: DPO training trên 2k English pairs khiến model ngắn gọn hơn (conciseness bias từ UltraFeedback), trong khi AlpacaEval-lite judge thường ưu tiên responses dài và chi tiết hơn. Điều này nhất quán với quan sát từ NB4: SFT thắng ở 3/4 helpfulness prompts nhờ output dài hơn và nhiều chi tiết hơn.

**Kết luận tổng thể:** Pattern benchmark nhất quán với framing alignment tax của deck §8.1: DPO cải thiện knowledge-recall (MMLU +3.5pp) nhưng giảm open-ended win-rate (AlpacaEval −20pp). Trade-off này phản ánh việc model học preference signal từ UltraFeedback — ưu tiên accuracy và safety hơn verbosity — khác với tiêu chí của AlpacaEval judge vốn thiên về response dài và đầy đủ hơn.

---

## Bonus

- [x] Đã thực hiện β-sweep sơ bộ (β=0.05 vs 0.1) — xem cell 144 trong notebook
- [ ] Đã push lên HuggingFace Hub
- [ ] Đã release GGUF
- [ ] Đã link W&B run public
- [ ] Đã làm cross-judge comparison

---

## Điều ngạc nhiên nhất khi làm lab này

Điều ngạc nhiên nhất là **reward gap có thể dương ngay từ bước đầu** (~0.12 tại step 10) — trước khi DPO training có đủ thời gian để học. Tìm hiểu thêm thì ra Qwen2.5-3B-bnb-4bit đã được RLHF/DPO trước từ Alibaba, nên SFT checkpoint (policy) đã có implicit preference signal trước khi ta apply DPO. Điều này khiến việc đánh giá "DPO có thực sự improve không" trên base model đã-aligned trở nên phức tạp hơn so với training từ một raw pretrained model.