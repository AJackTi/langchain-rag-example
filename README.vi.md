> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# LangChain v1.x RAG Example (`langchain-rag-example`)

> **Dự án #1 / 9 trong lộ trình học thực chiến RAG (mỗi thư viện một repo độc lập):**
> Nắm vững toàn bộ kiến thức **Core RAG** từ gốc bằng **LangChain v1.x** (LCEL hiện đại, không dùng các chain cũ đã bỏ như `RetrievalQA`), chạy nhẹ trên máy cá nhân (Apple Silicon 16 GB RAM, không cần Docker).

```text
data/docs/*.md
   │
   ▼  [1. Path-safe Loader + Metadata]        src/langchain_rag/ingest.py
   ▼  [2. MarkdownHeader + Recursive Split]   src/langchain_rag/ingest.py
   ├──────────────────────────┬──────────────────────────┐
   ▼                          ▼                          │
Chroma Vector Store      BM25 JSON Corpus                │
(.chroma/, cosine)       (.chroma/bm25_corpus.json)      │
   │                          │                          │
   └──────────┬───────────────┘                          │
              ▼  [3. Hybrid Search: Dense + BM25 + RRF]  src/langchain_rag/retrieval.py
              ▼  [4. Metadata Filter & min_vector_score]
              ▼  [5. LCEL Grounded Prompt + Citations]   src/langchain_rag/rag_chain.py
              ▼  [6. Hit@K & MRR Evaluation]             src/langchain_rag/eval.py
```

---

## 1. Sáu kiến thức RAG cốt lõi bạn sẽ nắm vững từ repo này

| # | Kiến thức RAG | Vì sao quan trọng | Xem trực tiếp trong code |
|---:|---|---|---|
| 1 | **Ingestion & Metadata** | Gắn `source`, `category`, `section_path`, `chunk_id` giúp lọc đúng phạm vi và truy ngược nguồn. Chặn path traversal / symlink escape khi đọc tài liệu. | `src/langchain_rag/ingest.py` |
| 2 | **Structure-aware vs Naive Chunking** | Cắt theo số ký tự cố định làm gãy tiêu đề và ngữ cảnh; cắt 2 tầng (`MarkdownHeaderTextSplitter` → `RecursiveCharacterTextSplitter`) giữ nguyên ngữ nghĩa từng mục. | `split_documents_structured()` vs `split_documents_naive()` |
| 3 | **Dense Vector Search (Chroma)** | Tìm theo ngữ nghĩa (cosine similarity), xử lý tốt câu hỏi diễn đạt lại (paraphrase). | `HybridRetriever._retrieve_vector()` |
| 4 | **BM25 + Hybrid Search (RRF)** | Pure vector dễ trượt với mã định danh chính xác (`ERR-4021`, `SVC-AUTH-02`, `SLA-99.95`). Kết hợp **Dense + BM25** bằng **Reciprocal Rank Fusion** (`1 / (60 + rank)`) cho kết quả ổn định nhất. | `tokenize()`, `reciprocal_rank_fusion()` |
| 5 | **Grounded Prompting, Citations & Refusal** | Ép LLM chỉ trả lời từ Context kèm trích dẫn `[chunk_id]`, và **từ chối** mọi câu trả lời không có citation hợp lệ hoặc trích dẫn `chunk_id` không hề được truy xuất. Nếu retrieval không trả về chunk nào thì từ chối ngay mà không gọi LLM (hybrid/vector luôn trả về chunk gần nhất trừ khi đặt `min_vector_score`). | `src/langchain_rag/rag_chain.py` |
| 6 | **Retrieval Evaluation (`Hit@K`, `MRR`)** | Không đánh giá RAG bằng cảm giác — đo định lượng `vector` vs `bm25` vs `hybrid` trên bộ câu hỏi chuẩn hóa (`data/eval_questions.json`). | `src/langchain_rag/eval.py` |

---

## 2. Cài đặt nhanh (3 bước)

Yêu cầu: **Python 3.11+** (đã kiểm thử với Python 3.13 trên macOS Apple Silicon).

```bash
# 1. Tạo môi trường ảo độc lập và cài gói
make setup

# 2. Tạo file cấu hình local (không commit .env lên Git)
cp .env.example .env

# 3. Chạy thử toàn bộ bài demo ngay (mặc định RAG_PROVIDER=fake, không cần API key hay Ollama)
make demo
```

---

## 3. Chọn chế độ LLM & Embedding trong `.env`

Repo hỗ trợ 3 chế độ qua biến `RAG_PROVIDER` trong `.env`:

### A. `RAG_PROVIDER=fake` *(mặc định — chạy thử tức thì & CI offline)*
* Không cần API key, không tốn RAM/GPU, không tải model.
* **Lưu ý quan trọng:** `fake` sử dụng token-hashing embedding và bộ trích xuất từ khóa đơn giản nên **chỉ dùng để học cấu trúc pipeline, kiểm tra chunking/BM25/RRF/citation và chạy unit test**. Để thấy rõ sự vượt trội của Vector & Hybrid trên các câu hỏi đồng nghĩa (semantic paraphrase) trong `eval`, hãy chuyển sang `ollama` hoặc `openai`.

### B. `RAG_PROVIDER=ollama` *(miễn phí 100%, chạy local trên Mac M1/M2/M3 16 GB RAM)*
1. Bật Ollama và tải 2 model gọn nhẹ (~2.3 GB tổng dung lượng):
   ```bash
   ollama serve
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```
2. Sửa `.env`:
   ```dotenv
   RAG_PROVIDER=ollama
   RAG_CHAT_MODEL=qwen2.5:3b
   RAG_EMBED_MODEL=nomic-embed-text
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   ```
3. Chạy lại `make ingest` (bắt buộc re-ingest mỗi khi đổi embedding model vì số chiều vector thay đổi!) rồi chạy `make eval` và `ask`.

### C. `RAG_PROVIDER=openai` *(nhẹ RAM nhất ~250 MB — hỗ trợ OpenAI)*
Sửa `.env` (chỉ đặt key ở file `.env` cá nhân, tuyệt đối không commit):
```dotenv
RAG_PROVIDER=openai
OPENAI_API_KEY=your-real-api-key
RAG_CHAT_MODEL=gpt-4o-mini
RAG_EMBED_MODEL=text-embedding-3-small
```
Sau đó chạy lại `make ingest`.

Chế độ này chỉ được viết cho API của chính OpenAI; bộ test không gọi endpoint thật nào. Các endpoint tương thích OpenAI khác (Gemini, OpenRouter, ...) có thể cấu hình qua `OPENAI_BASE_URL` nhưng **chưa được kiểm thử**: khi đó embedding được gửi dạng văn bản thuần thay vì token ID của OpenAI, và endpoint phải phục vụ cả chat lẫn embedding. Với endpoint chỉ có chat như Groq, hãy trỏ embedding sang nơi khác bằng `RAG_EMBED_BASE_URL` và `RAG_EMBED_API_KEY` (cũng chưa kiểm thử live; bắt buộc có key riêng để key chat không bao giờ bị gửi sang host khác).

---

## 4. Năm bài thực hành để nắm chắc RAG

### Bài 1: So sánh Naive Chunking vs Structure-aware Chunking
```bash
.venv/bin/python -m langchain_rag inspect-chunks --file data/docs/incident_runbook.md --chunk-size 350 --chunk-overlap 50
```
Quan sát cách naive splitting cắt ngang câu/tiêu đề và mất `section_path`, trong khi structure-aware splitting giữ trọn bối cảnh từng mục `Runbook > Mã lỗi xác thực > ERR-4021`.

### Bài 2: Ingest dữ liệu & kiểm tra idempotency
```bash
.venv/bin/python -m langchain_rag ingest
```
Chạy lại lệnh này sau khi thêm/sửa/xóa file trong `data/docs/`: cả Chroma collection lẫn `.chroma/bm25_corpus.json` đều được đồng bộ sạch, không trùng chunk cũ. Chỉ mục mới được dựng song song rồi mới thay thế, nên nếu ingest lỗi giữa chừng thì chỉ mục cũ vẫn dùng được.

### Bài 3: So sánh `vector` vs `bm25` vs `hybrid` + lọc Metadata
```bash
# Tìm theo mã lỗi chính xác
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode vector --k 3
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode bm25 --k 3
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode hybrid --k 3

# Lọc cứng theo metadata category (architecture | runbook | policy | faq)
.venv/bin/python -m langchain_rag retrieve "hóa đơn VAT" --mode hybrid --category policy --k 3

# Thử đặt ngưỡng cosine similarity trước bước RRF
.venv/bin/python -m langchain_rag retrieve "sao Hỏa" --mode vector --min-vector-score 0.5 --k 3
```

### Bài 4: Hỏi đáp có trích dẫn `[chunk_id]` & chống bịa (Refusal)
```bash
# Câu hỏi có trong tài liệu -> trả lời kèm [incident_runbook#...]
.venv/bin/python -m langchain_rag ask "Lỗi ERR-4021 nguyên nhân là gì và xử lý ra sao?" --mode hybrid --k 3

# Câu hỏi ngoài phạm vi tài liệu -> từ chối trả lời thay vì bịa đặt
.venv/bin/python -m langchain_rag ask "VelaCloud có trung tâm dữ liệu đặt trên sao Hỏa không?" --mode hybrid --k 3
```

Dòng `Reason` cho biết vì sao bị từ chối: `no_evidence`, `model_declined`, `no_valid_citation` hoặc `unknown_citation`. Model nhỏ hay quên trích dẫn sẽ bị từ chối. Bước này chỉ kiểm tra `chunk_id` có thật, không kiểm tra nội dung chunk có chứng minh câu trả lời hay không (xem Self-RAG ở repo #2).

### Bài 5: Đo chất lượng retrieval bằng `Hit@K` và `MRR`
```bash
.venv/bin/python -m langchain_rag eval --k 3
```
Hãy thử chạy `eval` khi dùng `ollama` (`nomic-embed-text`) hoặc `openai` (`text-embedding-3-small`), sau đó thay đổi `--chunk-size` / `--chunk-overlap` lúc `ingest` và đo lại để thấy tác động thực sự của chunking lên `Hit@K` và `MRR`.

---

## 5. Kiểm thử & Lưu ý bảo mật

Chạy toàn bộ bộ test tự động (hoàn toàn offline, không cần API key hay Ollama):
```bash
make test
```

Các nguyên tắc an toàn đã áp dụng trong dự án:
* **Không lưu bí mật trong mã nguồn:** `.env` nằm trong `.gitignore`; chỉ `.env.example` (giá trị giả) được đưa lên Git.
* **Không dùng `pickle`:** chỉ mục BM25 được lưu dạng UTF-8 JSON an toàn (`.chroma/bm25_corpus.json`) với cơ chế ghi nguyên tử (atomic replace).
* **Chặn path traversal & symlink escape:** mọi đường dẫn tài liệu được kiểm tra bằng `Path.resolve().is_relative_to(base_dir.resolve())`.
* **Context không đáng tin cậy:** văn bản truy xuất nằm trong khối `<context>` ở human message, không nằm trong system prompt. Cách này giảm rủi ro prompt injection chứ không loại bỏ hoàn toàn.
* **Dependency khóa hash:** `make setup` cài từ `requirements.lock`; chạy `make lock` (cần `uv`) sau khi sửa dependency.
* **CLI thuần:** không mở cổng mạng hay web server ra bên ngoài.

---

## 6. Tham chiếu chính thức để học sâu thêm về LangChain RAG

* **Bộ bài học RAG từng bước chính thức của LangChain:** [langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch) *(Query Translation, Routing, Multi-Representation Indexing, RAPTOR, CRAG, Self-RAG)*
* **Tài liệu chính thức LangChain Python:** [LangChain RAG Tutorial](https://docs.langchain.com/oss/python/langchain/rag)
* **Dự án tiếp theo trong lộ trình (#2/9):** [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) — nâng cấp từ Core RAG lên **Agentic RAG, Corrective RAG (CRAG) & Self-RAG**.
