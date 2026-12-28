# Evaluating Small vs. Large Language Models with Document Retrieval (RAG)
Calibo AI Academy · Phase 2 · Module 11 — RAG & Vector Databases

**Domain:** Apex Technologies Pvt. Ltd. (Synthetic Employee Policy Collection)  
**Experiment Fingerprint:** `de8e274af316596b` | **Hardware:** NVIDIA Tesla T4 GPU (14.6 GB VRAM)

---

## 1. Objective
This experiment tests whether a compact 0.5B language model paired with document retrieval (RAG) can outperform a 14× larger 7B model without access to company documents.

We evaluated four configurations across a sealed 45-question held-out test set:
1. **`small_alone`:** `Qwen2.5-0.5B-Instruct` without policy documents.
2. **`large_alone`:** `Qwen2.5-7B-Instruct` (4-bit quantized) without policy documents.
3. **`small_rag`:** `Qwen2.5-0.5B-Instruct` + Top-5 retrieved policy chunks.
4. **`large_rag` (Extension):** `Qwen2.5-7B-Instruct` (4-bit) + the exact same Top-5 retrieved policy chunks.

---

## 2. Dataset & Retrieval Pipeline
* **Knowledge Base:** 12 fictional company policy documents (`SYN-01` through `SYN-12`) covering HR, Leave, Attendance, IT Security, Backups, Software Installation, Incident Response, Data Protection, Expenses, Travel, and Finance.
* **Section-Aware Chunking:** Each policy was split along its natural ALL-CAPS section headers into **50 inspectable chunks**, each prefixed with its document ID and policy title (e.g., `SYN-01 (EMPLOYEE LEAVE POLICY) — LEAVE ENTITLEMENTS`).
* **Semantic Vector Index:** All 50 chunks were encoded into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2` and searched via exact cosine similarity (`TOP_K = 5`).
* **Evaluation Split (Strict Isolation):** 57 verified questions were split into **12 development questions** (used only to verify chunking and retrieval) and **45 held-out test questions** (40 answerable across direct facts, procedures, exceptions, and multi-passage rules; 5 unanswerable questions).
* **Retrieval Quality:** Both the development set and the 40 answerable test questions achieved **1.0000 (100%) All-Evidence Hit@5**.

---

## 3. Experimental Results (`n = 45` Held-Out Test Questions)

| Configuration | Overall Accuracy | Answerable (`n=40`) | Unanswerable (`n=5`) | Unsupported Claims (Hallucinations) | Valid Citations | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`small_alone` (0.5B)** | **8.89%** (4/45) | 0.0% (0/40) | 80.0% (4/5) | 42.22% (19/45) | N/A | 1.67 s |
| **`large_alone` (7B 4-bit)** | **11.11%** (5/45) | 0.0% (0/40) | **100.0%** (5/5) | **0.00%** (0/45) | N/A | **0.69 s** |
| **`small_rag` (0.5B + RAG)** | **73.33%** (33/45) | **80.0%** (32/40) | 20.0% (1/5) | 20.00% (9/45) | 0.0% (0/44) | **0.69 s** |
| **`large_rag` (7B + RAG)** | **91.11%** (41/45) | **90.0%** (36/40) | **100.0%** (5/5) | **0.00%** (0/45) | **97.4%** (38/39) | 3.15 s |

---

## 4. Key Findings
1. **Retrieval Beats Model Size on Private Company Knowledge:** Giving `0.5B` access to retrieved policies boosted overall accuracy from **8.89% to 73.33%** (**80.0%** on answerable questions), outperforming the 14× larger `7B` model without documents (`11.11%`).
2. **Larger Models Follow Grounding Rules Better:** Under strict zero-context grounding rules, `Qwen2.5-7B` (`large_alone`) abstained cleanly on **45/45** questions (`0.0%` hallucinations), whereas `Qwen2.5-0.5B` (`small_alone`) had unsupported claims on 19 of 45 questions (42.22%).
3. **The Small-Model "Abstention Trap" in RAG:** Showing 5 policy passages tempted `0.5B` to guess on **4 of 5 unanswerable questions** (`20.0%` unanswerable accuracy). Under identical retrieved context, `large_rag` (`7B`) resisted every trap (`100.0%` unanswerable accuracy).
4. **Multi-Clause Synthesis & Citations Require Scale:** All 12 errors in `small_rag` came from the generator rather than search (`1.0000` recall@5). `0.5B` scored **100% on single-fact questions** but struggled on multi-condition rules and omitted `[SYN-XX-CYY]` tags (`0%`). `large_rag` (`7B`) achieved **91.11% accuracy**, **0.0% hallucinations**, and **97.4%** valid citations.
5. **Prompt-Example Overfitting Discovery (`ae5f479f` vs. `de8e274a`):** Including a literal example tag (`for example: [SYN-01-C02]`) in `v2` caused `0.5B` to blindly output bare `[SYN-01-C02]` tags on 44/45 zero-context questions; removing the literal example in `v3` eliminated tag-only outputs (`0/135`).

## Repository structure and reproduction

- [ragpolicy_assignment.ipynb](ragpolicy_assignment.ipynb): experiment, retrieval, generation, and evaluation.
- `documents/`: 12 synthetic company-policy text files.
- `datasets/`: question dataset and verified questions.
- `chunks.json`: prepared policy chunks.
- `runs/`: recorded experiment manifest, responses, human grading, retrieval diagnostics, metrics and charts.

Install dependencies from `requirements.txt` in a suitable GPU environment. The original notebook is written for Google Colab and expects two input ZIPs under `/content/drive/MyDrive/ragpolicy`: `Employee_Policy_Assistant_RAG_12_Policies.zip` and `Employee_Policy_RAG_Evaluation_Dataset.zip`. Re-create these archives from the matching subdirectories in `documents/` and `datasets/`, or adapt the setup cell to read the included folders directly. The 7B model uses 4-bit quantization; check hardware and compatible PyTorch/CUDA/bitsandbytes versions before running. The last notebook cell is a Colab-specific export step and is optional when reviewing the existing outputs.

The figures above are from the supplied experiment artifacts and have not been independently reproduced. The policies and questions are fictional and the evaluation is limited to this specific benchmark.

## Author

Harshith Katta — Calibo AI Academy
