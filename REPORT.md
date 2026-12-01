# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Thanh Tùng · **MSSV:** 2A202603446 · **Provider / model:** `LLM_PROVIDER=openai` (Groq endpoint), `MODEL_STRONG=openai/gpt-oss-120b`, `MODEL_FAST=openai/gpt-oss-20b`

> **Lưu ý trạng thái chạy thực tế:** Toàn bộ mã nguồn Part 2–7 đã được hoàn thiện và vượt qua 20/20 bài kiểm tra offline (`pytest -q`). Tuy nhiên, quá trình chạy pipeline LLM đầy đủ bị chặn bởi giới hạn quota Free Tier (Gemini Free Tier giới hạn 20 req/ngày cho `gemini-3-flash`/`gemini-3.8-flash`; Groq Free Tier giới hạn `8,000 TPM` và `200,000 TPD` cho `openai/gpt-oss-20b` và `openai/gpt-oss-120b`, đã dùng hết `198,722 / 200,000` token ở bước `enrich` wiki sau 92/110 trang). Do đó, báo cáo dưới đây chỉ trình bày các số liệu thực tế đã đo/kiểm chứng được và ghi rõ các phần chưa chạy đủ benchmark.

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Trong [kb/llm.py](kb/llm.py) và [kb/flat_rag.py](kb/flat_rag.py), mọi hệ thống (`flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi cùng hàm `generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens`, và cùng qua `llm.chat()`. Sự khác biệt chỉ nằm ở phần `context` truyền vào prompt. Cache `out/cache/llm_cache.jsonl` lưu lại `sec` gốc nên khi replay cache vẫn ghi nhận đúng latency ban đầu.
   - Token và thời gian của từng thread song song được quản lý bằng `threading.local()` (`_local.usage`). Trong `imap()`/`pmap()`, mỗi worker reset bộ đếm cục bộ đầu/cuối tác vụ rồi cộng dồn kết quả vào bộ đếm `parent` của thread chính dưới khóa `_lock` qua hàm `_merge(parent, child)`.

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Mỗi file trong `data/raw/*.md` có front-matter gồm: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (khi đọc bằng `load_pages()` có thêm `slug` và `markdown`).
   - `prev`/`next` và `links` dùng ở Part 3 (`tool_follow_links` trong `kb/agentic_rag.py`) và Part 5 (tạo cạnh `NEXT`, `LINKS_TO` trong `deterministic_layer()` của `kb/graph_build.py`). `symbols` (tên API tách từ anchor `api.html#...`) dùng ở Part 5 để tạo node `Symbol`/`Object` và cạnh `MENTIONS`, `MEMBER_OF`.

3. **Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua?**
   - 25 câu hỏi gồm 6 nhóm: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` RAG sẽ yếu ở `multi_hop`, `cross_component`, `conflict` và `aggregation`, vì truy hồi 1 lần theo top-6 chunk dễ bỏ sót trang liên kết gián tiếp hoặc chỉ kéo về một phía của mâu thuẫn.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41,246 ký tự, 6,357 từ) / `examples-teammessages` (105 ký tự, 19 từ) · Số cặp gần trùng (shingle 5 từ, Jaccard ≥ 0.5): **16 cặp** khác section (`timeline-js` ↔ `timeline-react`, cao nhất 0.978) · Top symbol (266 symbol trên 34/110 trang): `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options` / `Chart.merge` / `Chart.expand` / `Chart.setProperties` / `Graph.neighbours` (cùng 6).

Nhận xét:
1. 16 cặp `timeline-js` ↔ `timeline-react` gần giống hệt nhau → các chunk trùng nội dung dễ cùng chiếm chỗ trong top-k, đẩy lùi các trang bổ sung khác.
2. Các API lõi như `Chart.load` (12 trang), `Chart.layout` (10 trang) xuất hiện phân tán nhiều section → cắt lẻ theo chunk khó gom đủ thông tin nối nhiều trang.
3. Một số chủ đề có mâu thuẫn giữa các trang (ví dụ xuất PDF ở `features/pdf-export` vs `about/security`, `integrations/third-party-libraries`, `installing/upgrading`).
4. Chênh lệch độ dài trang rất lớn (~393× giữa trang dài nhất và ngắn nhất) → nếu cắt thô không giữ heading breadcrumb, các chunk từ trang API dài sẽ mất ngữ cảnh hàm/component.

## 2. Chunking, BM25, flat RAG

Thống kê trên 110 trang: `fixed` (size=1200, overlap=200) tạo **499 chunk** (median 1,200 ký tự, max 1,200); `heading` tạo **808 chunk** (median 386 ký tự, max 3,577). Gold-page recall trung bình trên 23 câu có gold: `fixed` = **92.0%** vs `heading` = **93.5%**.

| Câu hỏi | Gold page | `fixed` top-6 recall | `heading` top-6 recall |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | 1.00 (đủ) | 1.00 (đủ) |
| `q04` (single_hop) | `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | 1.00 (đủ) | 1.00 (đủ) |
| `q06` (multi_hop) | `graph-nexus-features-self-links`, `graph-nexus-features-graph-centrality` | 1.00 (đủ) | 1.00 (đủ) |
| `q09` (cross_component) | `graph-nexus-basics-map-mode`, `graph-nexus-basics-combos` | 0.50 (thiếu `combos`) | 0.50 (thiếu `combos`) |
| `q10` (cross_component) | `graph-nexus-features-3d-view`, `graph-nexus-basics-map-mode` | 0.50 (thiếu `map-mode`) | 0.50 (thiếu `map-mode`) |
| `q11` (conflict) | `pdf-export`, `about-security`, `third-party-libraries` | 0.67 (thiếu `pdf-export`) | **1.00 (đủ cả 3)** |
| `q14` (cross_component) | `timeline-react-migration`, `timeline-js-migration` | 1.00 (đủ) | 1.00 (đủ) |
| `q18` (multi_hop) | `about-deprecation-process`, `installing-upgrading` | 0.50 (thiếu 1 trang) | 0.50 (thiếu 1 trang) |

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
- Breadcrumb (`Title > H2 > H3`) gắn trực tiếp tên tính năng/tài liệu vào mọi đoạn văn con, giúp các section ngắn (như `## Dependencies` trong `PDF Export`) vẫn chứa từ khóa chủ đề (`PDF Export`) để khớp truy vấn thay vì trôi mất ngữ cảnh như `fixed_chunks` (minh họa rõ ở `q11`: `heading` đạt recall 1.00 trong khi `fixed` chỉ đạt 0.67).
- `tokenize()` tách `GraphNexus.webGLSupport` thành cả token ghép lẫn từng thành phần (`graph`, `nexus`, `web`, `gl`, `support`), giúp BM25 khớp được cả truy vấn dùng đúng tên hàm lẫn truy vấn mô tả tự nhiên.

## 3. Agentic loop

- Đã cài đặt đầy đủ `judge()` (parse JSON an toàn qua `llm.parse_json`, ép kiểu và fallback về `"answer"` nếu JSON hỏng hoặc `sufficient=True`) và `answer()` với đủ 3 điều kiện dừng (judge chọn `"answer"`, hành động không thêm bằng chứng mới, hoặc hết `max_steps=4`). Đã pass 3 test offline tương ứng (`test_judge_falls_back_on_garbage`, `test_agentic_loop_follows_judge`, `test_agentic_loop_stops_when_stuck`).
- Trace thực tế trên 3 câu mẫu và thống kê chi phí so với `flat`: *Chưa thu thập được do `MODEL_FAST` (`openai/gpt-oss-20b`) đã chạm giới hạn 200K TPD của Groq Free Tier trước khi chạy trace.*

## 4. Compiled wiki

- `find_near_duplicates()` trên 110 trang phát hiện chính xác **16 cặp near-duplicate** khác section (các trang `graph-nexus-timeline-react-*` ánh xạ về bản gốc `graph-nexus-timeline-js-*`).
- **Kiểm chứng mâu thuẫn PDF trực tiếp trên trang gốc (`data/raw/`):**
  - `graph-nexus-features-pdf-export.md` (mục `## Dependencies`): *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
  - Trái ngược với 3 trang gốc khác:
    - `graph-nexus-about-security.md`: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*
    - `graph-nexus-integrations-third-party-libraries.md`: *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*
    - `graph-nexus-installing-upgrading.md`: liệt kê `pdfkit.standalone.js` và `svg-to-pdfkit.js` là *"Required for PDF export"* / *"Required for SVG to PDF export"*.
- Chi phí index wiki (`out/index_costs.json`): *Chưa sinh bản đầy đủ (đã enrich 92/110 trang vào `out/cache/llm_cache.jsonl` trước khi hết 200K TPD của `openai/gpt-oss-20b`; smoke test 5 trang trên Groq tốn 9 lời gọi, 7,296 token vào / 7,697 token ra, 21.1s, \$0.0043).*

## 5. Knowledge graph

Kết quả chạy thực tế lớp deterministic + derived (`python -m kb.graph_build --no-llm`): **398 node**, **1,398 cạnh**.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Node `Symbol` | 266 | deterministic |
| Node `Page` | 110 | deterministic |
| Node `Section` | 11 | deterministic |
| Node `Object` | 11 | deterministic |
| Cạnh `MENTIONS` | 434 | deterministic |
| Cạnh `LINKS_TO` | 347 | deterministic |
| Cạnh `MEMBER_OF` | 256 | deterministic |
| Cạnh `IN_SECTION` | 110 | deterministic |
| Cạnh `NEXT` | 95 | deterministic |
| Cạnh `RELATED` | 156 | derived |

- Lớp LLM (`extract_triples`) và lớp `similar_layer` đã cài đặt và pass test offline (`test_extract_triples_validates`, `test_derived_layer_related_and_mentioned_in`), nhưng chưa chạy full 110 trang trên Groq do giới hạn TPD/TPM, nên chưa có tỉ lệ triple bị loại và ví dụ triple LLM thực tế.

## 6. GraphRAG

Đo trực tiếp trên đồ thị `--no-llm` cho câu `q11` (*"Does PDF export in Nexus require any third-party library?"*):
- **Có hub cut-off (`HUB_DEGREE=40`):** seed gồm `page:graph-nexus-integrations-third-party-libraries`, `page:graph-nexus-about-security`, `page:graph-nexus-basics-architecture`. Subgraph mở rộng 2-hop thu được **22 node, 35 cạnh**; 6 trang được gắn passage là `graph-nexus-integrations-webgl`, `graph-nexus-features-pdf-export`, `graph-nexus`, `graph-nexus-basics-architecture`, `graph-nexus-api`, `graph-nexus-best-practices-obfuscation-requirements`. So với top-6 của `flat` (`heading`), `flat` giữ được cả 3 trang gold nhờ khớp từ khóa trực tiếp, còn đồ thị thiếu lớp LLM (`PDF export -[REQUIRES]-> PDFKit`) nên bị mất `about-security` và `third-party-libraries` khỏi top-6 passage.
- **Khi bỏ hub cut-off (`HUB_DEGREE=10^9`):** subgraph phình lên **122 node, 181 cạnh** (~5.5× số node), kéo theo các trang không liên quan như `graph-nexus-basics-map-mode` và `graph-nexus-features-chart-export` vào top-6 passage do đi xuyên qua các node bậc cao.

## 7. Benchmark

*Chưa chạy được đủ 6 hệ thống × 25 câu (`out/benchmark.md` chưa được sinh) do chạm giới hạn quota API (Gemini Free Tier 20 RPD; Groq Free Tier 200K TPD / 8K TPM).*

- **Công thức điểm hoà vốn (khi có số liệu `index_costs.json` và `benchmark.md`):**
  $$N_{\text{hoà vốn}} = \frac{\text{Cost}_{\text{index}}}{\text{Cost/q}_{\text{baseline}} - \text{Cost/q}_{\text{indexed}}}$$
  Nếu $\text{Cost/q}_{\text{indexed}} \ge \text{Cost/q}_{\text{baseline}}$ (do vẫn nhồi context lớn lúc hỏi) thì chi phí index **không bao giờ** hoà vốn.
- **Thiên lệch cần lưu ý khi judge cùng model với generator:** theo Zheng et al. (2023) và Panickssery et al. (2024), judge dùng chung model với generator có xu hướng tự ưu tiên câu trả lời do chính mình sinh ra (self-preference) và ưu tiên câu trả lời dài/trình bày mượt (verbosity bias). Ngoài ra, cỡ mẫu 25 câu là nhỏ (1 câu lệch tương đương 4 điểm %) và chỉ chạy 1 lượt nên cần bootstrap CI 95% (1,000 lần lấy mẫu lại) trước khi kết luận hệ thống nào thắng có ý nghĩa thống kê.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật cỡ ~110 trang (~490 KB) và nhiều truy vấn tra cứu API trực tiếp như corpus này, bước tối ưu đầu tiên đáng làm nhất là `flat` RAG dùng `heading_chunks` (breadcrumb) + BM25 có tách `camelCase`/dấu chấm (đã đạt **93.5%** gold-page recall top-6 mà không tốn chi phí LLM index hay latency mở rộng đồ thị). Chỉ nên đầu tư thêm `agentic` hoặc `compiled wiki` / `GraphRAG` có lớp semantic khi tập câu hỏi thực tế có tỷ lệ cao các câu `multi_hop`, `cross_component` hoặc cần kiểm tra mâu thuẫn liên trang như `q11`, nơi chi phí index một lần mới có cơ hội phát huy tác dụng."*
