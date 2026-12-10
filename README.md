# SQLPilot

SQLPilot turns natural-language questions into SQL with a small open model (Qwen2.5-Coder-1.5B-Instruct). An agent loop runs the generated SQL and feeds any error back to the model. The model is fine-tuned with QLoRA and scored by **execution accuracy** on the Spider benchmark.

```
question ──► schema retrieval (sentence-embedding table ranking)
         ──► Qwen2.5-Coder-1.5B (+ optional QLoRA adapter) ──► SQL
         ──► execute on SQLite (read-only, timeout)
               ├─ error / empty ──► error text fed back to the model, retry (≤ 2)
               └─ rows ──► answer
eval: result-set equivalence against the gold query (not string match), on all 1,034 Spider dev questions
```

## Results (Spider dev, 1,034 questions, RTX 3050 4 GB)

| Setup | Execution accuracy | Invalid SQL | s / query |
|---|---:|---:|---:|
| Base model, single shot | **54.7%** | 22.8% | 1.17 |
| Base + self-correction agent (2 retries) | **57.4%** (+2.6 pts) | 16.4% | 2.48 |
| + QLoRA fine-tune on Spider train | *training in progress* | | |

The agent rescued 27 queries that the single-shot model got wrong. Most were `no such column` errors on a table alias inside a JOIN (e.g. `T1.Name`), fixed once the SQLite error was fed back. Raw per-question logs are in `results/*.json`.

## What's inside
| File | Role |
|---|---|
| `sqlpilot/data.py` | Spider download, schemas rendered as `CREATE TABLE` text |
| `sqlpilot/retrieval.py` | sentence-transformer embeddings that rank tables by relevance to the question |
| `sqlpilot/model.py` | prompt format, batched generation, SQL extraction |
| `sqlpilot/agent.py` | generate → execute → repair loop, with a trace of every attempt |
| `sqlpilot/execution.py` | sandboxed execution with a timeout; order-aware result comparison |
| `sqlpilot/api.py` | FastAPI service: `POST /query`, `GET /health` |
| `scripts/train.py` | QLoRA (4-bit, r=16, all attention + MLP projections), resumable |
| `scripts/evaluate.py` | full-dev evaluation → `results/<name>.json` |
| `tests/` | unit tests (pytest), run in GitHub Actions on every push |

## Run
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt
python -m scripts.evaluate --name base                       # baseline
python -m scripts.evaluate --name base_agent --retries 2     # + agent
python -m scripts.train --out checkpoints/lora --batch 1 --accum 16 --resume
bash scripts/run_all.sh                                       # the whole pipeline, resumable
uvicorn sqlpilot.api:app                                      # serve
```

## Next
- Finish the QLoRA run (stopped at step 121/428 to free the laptop GPU), then evaluate adapter, adapter + agent, and adapter + agent + retrieval
- An RL stage (GRPO) that uses the execution checker as the reward, with perturbed test databases to stop reward hacking
