# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Thanh Tùng · **MSSV:** 2A202603446 · **Provider / model:** `LLM_PROVIDER=openai` (Groq endpoint), `MODEL_STRONG=openai/gpt-oss-120b`, `MODEL_FAST=qwen/qwen3.8-27b`

> **Trạng thái chạy thực tế:** Toàn bộ code Part 2–7 pass `pytest -q` (20/20). Đã chạy hoàn chỉnh `compile_wiki` (110 trang → 22 chủ đề), `graph_build --no-llm` (398 node / 1,398 cạnh) và benchmark thực tế cho `closed_book` (25/25 câu), `flat` (25/25 câu), `wiki` (13/25 câu, `q01`–`q13`) trước khi `openai/gpt-oss-120b` chạm trần **200,000 tokens/ngày** của Groq Free Tier (các hệ thống `agentic`, `graph`, `hybrid` và 12 câu cuối của `wiki` cần chạy bù sau khi quota reset hoặc đổi key).

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Trong [kb/llm.py](kb/llm.py) và [kb/flat_rag.py](kb/flat_rag.py), mọi hệ thống đều gọi chung hàm `generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens` và cùng đi qua `llm.chat()`; chỉ khác `context` đưa vào. Cache `out/cache/llm_cache.jsonl` lưu `sec` gốc nên replay cache vẫn ghi nhận đúng latency ban đầu.
   - Mỗi thread dùng `threading.local()` (`_local.usage`); trong `imap()`/`pmap()`, worker reset bộ đếm cục bộ đầu/cuối tác vụ rồi cộng dồn vào `parent` dưới `_lock` qua `_merge(parent, child)`.

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Front-matter gồm: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (cộng `slug` và `markdown`).
   - `prev`/`next` và `links` dùng ở Part 3 (`tool_follow_links` trong `kb/agentic_rag.py`) và Part 5 (`NEXT`, `LINKS_TO` trong `deterministic_layer()`). `symbols` dùng ở Part 5 để tạo node `Symbol`/`Object` và cạnh `MENTIONS`, `MEMBER_OF`.

3. **Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua?**
   - 25 câu gồm 6 nhóm: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` RAG sẽ yếu ở `conflict`, `cross_component`, `multi_hop` và `aggregation` vì top-6 chunk cục bộ dễ bỏ sót mảnh ghép hoặc chỉ lấy một phía khi có mâu thuẫn.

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

Nhận xét: (1) 16 cặp `timeline-js` ↔ `timeline-react` gần trùng dễ chiếm chỗ cùng nhau trong top-k; (2) các API lõi như `Chart.load` rải trên 12 trang khiến chunk lẻ khó gom đủ; (3) chủ đề PDF export có mâu thuẫn giữa `features/pdf-export` và `about/security`, `integrations/third-party-libraries`; (4) độ dài trang chênh 393× nên cần breadcrumb giữ ngữ cảnh.

## 2. Chunking, BM25, flat RAG

Thống kê trên 110 trang: `fixed` (size=1200, overlap=200) tạo **499 chunk** (median 1,200 ký tự, max 1,200); `heading` tạo **808 chunk** (median 386 ký tự, max 3,577). Gold-page recall top-6 trên 23 câu có gold: `fixed` = **92.0%** vs `heading` = **93.5%**.

| Câu hỏi | Gold page | `fixed` top-6 recall | `heading` top-6 recall |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | 1.00 | 1.00 |
| `q04` (single_hop) | `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | 1.00 | 1.00 |
| `q06` (multi_hop) | `graph-nexus-features-self-links`, `graph-nexus-features-graph-centrality` | 1.00 | 1.00 |
| `q09` (cross_component) | `graph-nexus-basics-map-mode`, `graph-nexus-basics-combos` | 0.50 | 0.50 |
| `q10` (cross_component) | `graph-nexus-features-3d-view`, `graph-nexus-basics-map-mode` | 0.50 | 0.50 |
| `q11` (conflict) | `pdf-export`, `about-security`, `third-party-libraries` | 0.67 (thiếu `pdf-export`) | **1.00 (đủ cả 3)** |
| `q14` (cross_component) | `timeline-react-migration`, `timeline-js-migration` | 1.00 | 1.00 |
| `q18` (multi_hop) | `about-deprecation-process`, `installing-upgrading` | 0.50 | 0.50 |

**Vì sao breadcrumb và `tokenize()` giúp BM25?** Breadcrumb (`Title > H2 > H3`) giữ nguyên tên trang/mục trong từng chunk ngắn (như `## Dependencies` trong `PDF Export`, giúp `q11` đạt 1.00 recall thay vì 0.67). `tokenize()` tách `GraphNexus.webGLSupport` thành cả cụm ghép lẫn từng từ (`graph`, `nexus`, `web`, `gl`, `support`), khớp được cả truy vấn tên hàm lẫn ngôn ngữ tự nhiên.

## 3. Agentic loop

- Đã cài đặt đầy đủ `judge()` (parse JSON an toàn qua `llm.parse_json` với fallback `"answer"`) và `answer()` với 3 điều kiện dừng (đủ ngữ cảnh, kẹt không thêm bằng chứng mới, hết `max_steps=4`), pass cả 3 test offline (`test_judge_falls_back_on_garbage`, `test_agentic_loop_follows_judge`, `test_agentic_loop_stops_when_stuck`).
- Trace thực tế và chi phí so với `flat`: *Chưa chạy do `MODEL_STRONG` (`openai/gpt-oss-120b`) chạm trần 200K TPD khi đang chạy hệ thống `wiki`.*

## 4. Compiled wiki

- `find_near_duplicates()` phát hiện **16 cặp near-duplicate** khác section (`timeline-react-*` → `timeline-js-*`); biên dịch ra **22 bài viết chủ đề** và **5 dòng `CONFLICT:`** trong `data/wiki/_lint.md`.
- **Dòng `CONFLICT:` trích nguyên văn từ `data/wiki/export.md` (`_lint.md`):**
  > `- **CONFLICT:** PDF export requires no external dependencies because the writer is built into Nexus [graph-nexus-features-pdf-export] **vs** PDF export can also use the third‑party SVG-to-PDFKit library [graph-nexus-integrations-third-party-libraries].`
- **Kiểm chứng trên trang gốc (`data/raw/`):** khớp thực tế — `graph-nexus-features-pdf-export.md` ghi *"None. The PDF writer is built into Nexus..."*, trái ngược với `graph-nexus-about-security.md` (*"requires importing PDFKit and optionally SVG-to-PDFKit"*), `graph-nexus-integrations-third-party-libraries.md` (*"PDF export uses PDFKit and can also use SVG-to-PDFKit"*) và `graph-nexus-installing-upgrading.md` (yêu cầu `pdfkit.standalone.js`, `svg-to-pdfkit.js`).
- **Chi phí index wiki (`out/index_costs.json`):** ghi nhận **22 lời gọi** biên dịch chủ đề (`strong`), **46,065** token vào / **37,309** token ra, 93.3s LLM, **\$0.0293** (lưu ý: 110 lời gọi `enrich` ở bước trước đã được ghi vào `out/page_notes.json` trước lượt chạy compile cuối nên không cộng vào thống kê 22 lời gọi này).

## 5. Knowledge graph

Kết quả chạy lớp deterministic + derived (`python -m kb.graph_build --no-llm`): **398 node**, **1,398 cạnh**.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Node `Symbol` / `Page` / `Section` / `Object` | 266 / 110 / 11 / 11 | deterministic |
| Cạnh `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | deterministic |
| Cạnh `RELATED` | 156 | derived |

- Lớp LLM (`extract_triples`) và `similar_layer` đã cài đặt, pass test offline (`test_extract_triples_validates`, `test_derived_layer_related_and_mentioned_in`), nhưng chưa chạy full 110 trang do hết 200K TPD của `MODEL_STRONG`.

## 6. GraphRAG

Đo trực tiếp trên đồ thị `--no-llm` cho câu `q11`:
- **Có hub cut-off (`HUB_DEGREE=40`):** seeds = `['page:graph-nexus-integrations-third-party-libraries', 'page:graph-nexus-about-security', 'page:graph-nexus-basics-architecture']`; subgraph thu được **22 node, 35 cạnh**; 6 trang gắn passage gồm `webgl`, `pdf-export`, `graph-nexus`, `basics-architecture`, `api`, `obfuscation-requirements` (thiếu lớp LLM nên mất `about-security` và `third-party-libraries` khỏi top-6 passage so với `flat`).
- **Khi bỏ hub cut-off (`HUB_DEGREE=10^9`):** subgraph phình lên **122 node, 181 cạnh** (~5.5× số node), kéo theo các trang nhiễu như `basics-map-mode`, `features-chart-export`.

## 7. Benchmark

Số liệu thực tế hiện có từ `out/benchmark.md` (`closed_book` 25/25, `flat` 25/25, `wiki` 13/25 câu `q01`–`q13`; `agentic`, `graph`, `hybrid` chưa chạy do chạm 200K TPD):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book (n=25) | 34% | 0% | 1.78 | 1.0 | 115 / 411 | 0.0003 | 0 |
| flat (n=25) | 88% | 93% | 10.67 | 1.0 | 1063 / 240 | 0.0003 | 0 |
| wiki (n=13) | 69% | 96% | 19.82 | 1.0 | 2101 / 285 | 0.0005 | 0 |

1. **Hệ thống thắng theo loại câu và dẫn chứng:**
   - `flat` vượt trội `closed_book` (+54 điểm %, bootstrap 95% CI `[+0.36, +0.72]`, n=25): `closed_book` đoán mò và sai hoàn toàn ở `unanswerable` (`q24`, `q25` = 0.0 vs `flat` = 1.0) cũng như các API đặc thù (`q01`, `q02`, `q08`, `q12` = 0.0).
   - `wiki` thắng `flat` trên `conflict` (`q11`: `wiki` = **1.0** vs `flat` = **0.5**) và `aggregation` (`q07`: `wiki` = **1.0** vs `flat` = **0.5**), vì trang `export.md` của wiki đặt sẵn mục `## Conflicts and caveats` cạnh `## Key facts` giúp model nêu rõ cả hai phía mâu thuẫn. Ngược lại `wiki` thua `flat` ở `q04` (`0.0` vs `1.0`), `q09` (`0.0` vs `0.5`) và `q10` (`0.0` vs `1.0`).
2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - **Không hoàn toàn.** Dù `flat` đạt recall `1.0` ở `q11`, nó vẫn chỉ đạt `0.5` vì trả lời phiến diện theo PDFKit mà không nêu mâu thuẫn; ở `q07` (`recall=1.0`, `score=0.5`), `flat` liệt kê thiếu `betweenness`.
   - Đáng chú ý nhất là `wiki` ở `q04` và `q09`: đạt **`recall = 1.0`** nhưng **`score = 0.0`**! Nguyên nhân trực tiếp là bước `page_notes()` đã cắt ngắn trang ở `[:5000]` ký tự để tiết kiệm token trên Groq Free Tier, khiến phần thông tin ở nửa sau các trang dài (`basics-combos` 16,080 ký tự, `basics-map-mode` 8,765 ký tự, `features-3d-view` 6,192 ký tự) bị rơi mất khi biên dịch wiki.
3. **Điểm hoà vốn của wiki:**
   - Chi phí index `wiki` đã ghi nhận là **\$0.0293** (riêng 22 call compile). Khi hỏi, `wiki` tốn **\$0.0005/câu** (2,101 in / 285 out), **đắt hơn** `flat` (**\$0.0003/câu**, 1,063 in / 240 out) do bài wiki tổng hợp dài hơn top-6 chunk. Vì $\text{Cost/q}_{\text{wiki}} > \text{Cost/q}_{\text{flat}}$, `wiki` **không bao giờ hoà vốn** bằng tiết kiệm token lúc hỏi; giá trị của nó nằm ở chất lượng tổng hợp/phát hiện mâu thuẫn (`q07`, `q11`) chứ không ở giảm chi phí truy vấn.
4. **Kiểm tra tay 5 câu của judge (`flat`) và thiên lệch:**
   - Kiểm tra 5 câu trên `flat` (`q01`=1.0, `q07`=0.5 thiếu betweenness, `q09`=0.5 thiếu chi tiết không mở được combo trong map mode, `q11`=0.5 không nêu mâu thuẫn, `q19`=0.5 cú pháp import sai): **đồng ý 5/5 (100%)** với judge.
   - Judge dùng cùng `MODEL_STRONG` (`openai/gpt-oss-120b`) với generator có thể mang **self-preference bias** (tự đánh giá cao văn phong/lập luận của chính mình) và **verbosity bias** (Zheng et al. 2023; Panickssery et al. 2024).
5. **Giới hạn và ý nghĩa thống kê (bootstrap 95% CI, 1000 lần):**
   - `flat − closed_book` (n=25): CI 95% = **`[+0.36, +0.72]`** (không chứa 0 → khác biệt có ý nghĩa thống kê).
   - `wiki − flat` (n=13 câu ghép cặp `q01`–`q13`): hiệu trung bình = `-0.115`, CI 95% = **`[-0.423, +0.154]`** (chứa 0 → chưa đủ bằng chứng kết luận hơn thua). Giá token dùng mức tham chiếu Groq (`0.15 / 0.60` USD/1M), mỗi câu chỉ chạy 1 lần, và còn thiếu `agentic`, `graph`, `hybrid`.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK cỡ ~110 trang, tôi sẽ chọn **`flat` RAG (`heading_chunks` + BM25 tách `camelCase`) làm hệ thống mặc định** vì đã đạt **88% accuracy** (93% recall) với chi phí chỉ **\$0.0003/câu** và không tốn chi phí index. Nếu sản phẩm cần phát hiện mâu thuẫn tài liệu hoặc tổng hợp nhiều trang như `q07`/`q11` (nơi `wiki` đạt 100% so với 50–75% của `flat`), có thể bổ sung `compiled wiki` nhưng **không được cắt ngắn trang gốc dưới độ dài trang thực tế** (như mức `[:5000]` đã làm `wiki` rớt xuống 0.0 ở `q04`/`q09`)."*
