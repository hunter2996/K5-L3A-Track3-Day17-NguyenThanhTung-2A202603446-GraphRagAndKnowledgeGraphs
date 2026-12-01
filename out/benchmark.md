# Benchmark results

25 questions · generator = MODEL_STRONG (`openai/gpt-oss-120b`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.15 / 0.6

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 34% | 0% | 1.78 | 1.0 | 115 / 411 | 0.0003 | 0 |
| flat | 88% | 93% | 10.67 | 1.0 | 1063 / 240 | 0.0003 | 0 |
| wiki | 69% | 96% | 19.82 | 1.0 | 2101 / 285 | 0.0005 | 0 |

## Accuracy by question type

| type | closed_book | flat | wiki |
|---|---|---|---|
| aggregation (n=2) | 0% | 75% | 100% |
| conflict (n=1) | 0% | 50% | 100% |
| cross_component (n=3) | 100% | 83% | 0% |
| multi_hop (n=4) | 62% | 100% | 100% |
| single_hop (n=13) | 23% | 88% | 75% |
| unanswerable (n=2) | 0% | 100% | – |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 22 | 46065 / 37309 | 93.3 | 0.0293 |

## Per-question scores

| id | type | closed_book | flat | wiki |
|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.0 | 1.0 | 1.0 |
| q03 | single_hop | 1.0 | 1.0 | 1.0 |
| q04 | single_hop | 1.0 | 1.0 | 0.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 |
| q06 | multi_hop | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 1.0 |
| q08 | single_hop | 0.0 | 1.0 | 0.5 |
| q09 | cross_component | 1.0 | 0.5 | 0.0 |
| q10 | cross_component | 1.0 | 1.0 | 0.0 |
| q11 | conflict | 0.0 | 0.5 | 1.0 |
| q12 | single_hop | 0.0 | 0.5 | 1.0 |
| q13 | single_hop | 0.0 | 0.5 | 0.5 |
| q14 | cross_component | 1.0 | 1.0 | – |
| q15 | single_hop | 0.0 | 1.0 | – |
| q16 | single_hop | 0.0 | 1.0 | – |
| q17 | multi_hop | 1.0 | 1.0 | – |
| q18 | multi_hop | 0.0 | 1.0 | – |
| q19 | single_hop | 0.5 | 0.5 | – |
| q20 | single_hop | 0.0 | 1.0 | – |
| q21 | aggregation | 0.0 | 1.0 | – |
| q22 | single_hop | 0.0 | 1.0 | – |
| q23 | multi_hop | 0.5 | 1.0 | – |
| q24 | unanswerable | 0.0 | 1.0 | – |
| q25 | unanswerable | 0.0 | 1.0 | – |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
