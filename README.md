# nextclick

Predicts the next product an anonymous shopper will click, from the clicks in their visit so far. Covers the whole path: raw click log, tuned baselines, two PyTorch models, daily updates, ONNX export, and an HTTP service with a staleness alarm.

![Share of next clicks found in the top 20, by day](results/staleness.png)

**A model left alone for a week lost over a third of its accuracy.** Recall@20 for the frozen GRU went from 66.5% on day 1 to 41.5% on day 7, because by then 31% of clicks were on products missing from its training data. A daily update that takes under 40 seconds on a CPU kept it at 69.4%.

## Why this is not a standard recommender demo

**The baselines are tuned.** [Ludewig et al. (2019)](https://arxiv.org/abs/1910.12781) found that nearest-neighbour methods often match neural ones on this kind of task. So the networks are compared with a session-kNN tuned over 24 settings on validation data, and with a Markov table.

**Unknown products count as misses.** The usual protocol removes test clicks on products missing from training. That hides the main way these models fail in practice. Here those clicks stay in and are scored as wrong. The filtered number is also in `results/results.json`, for comparison with papers.

**The model is tested over a week, not a day.** Training stops, then the model is scored on each of the next seven days, with and without daily updates.

## Results

Test week, 116,231 predictions. Recall@20 is how often the next click was in the top 20. MRR@20 also rewards ranking it higher.

| Method | Recall@20 | MRR@20 | Recall@20 on day 7 |
|---|---|---|---|
| Popularity | 2.8% | 0.007 | 1.3% |
| Markov | 54.7% | 0.266 | 39.4% |
| Session-kNN | 57.0% | 0.239 | 41.4% |
| GRU | 57.4% | 0.268 | 41.5% |
| Transformer | 57.0% | 0.263 | 41.2% |
| GRU + daily update | 67.6% | 0.299 | 69.4% |
| Session-kNN + daily refresh | 68.4% | 0.281 | 71.2% |
| Markov + daily refresh | 65.2% | 0.307 | 68.5% |

What this shows:

- **Freshness matters more than the choice of model.** The daily update adds 10.2 points of recall (95% interval 9.8 to 10.6). Swapping kNN for a GRU adds 0.4.
- **No single method wins.** Among frozen models the GRU has the best recall, and its MRR is 12% above kNN (0.268 against 0.239). Its MRR lead over Markov is too small to be sure of (interval -0.0001 to 0.0040).
- **With daily refreshes, simple methods hold up.** kNN has slightly better recall than the GRU (68.4% against 67.6%), and Markov has slightly better MRR (0.307 against 0.299). The GRU is the only one close to the top on both. Blending the three is the obvious next step.
- **The GRU beat the transformer** by 0.4 points of recall, with this training budget and one seed each.

### Serving

Measured on a 4-core cloud CPU, with the load generator and the Docker container on the same machine, 5,000 requests each:

| Clients | Requests per second | p50 | p99 |
|---|---|---|---|
| 1 | 229 | 4.3 ms | 6.1 ms |
| 4 | 445 | 8.7 ms | 15.1 ms |

The ONNX model gives the same top suggestion as PyTorch on all 18,561 day-7 predictions. An INT8 copy is 4.8 MB instead of 17.9 MB, with recall unchanged (69.5% against 69.4%).

## How it works

| Step | File | What it does |
|---|---|---|
| Data | `data.py` | Reads 33M clicks, splits by day, builds a vocabulary that only ever grows at the end |
| Baselines | `baselines.py`, `tune_knn.py` | Popularity, Markov, session-kNN (Numba) |
| Models | `models.py`, `train.py` | GRU and transformer, tied embeddings, sampled softmax with log-Q correction |
| Daily update | `update.py` | New products start as the average of their neighbours, then two passes over yesterday's clicks |
| Scoring | `evaluate.py`, `experiment.py` | One scoring path for every method; 95% intervals by resampling whole sessions |
| Serving | `export.py`, `serve.py` | ONNX Runtime behind FastAPI; no PyTorch in the image |

## Data

[YooChoose clicks, RecSys Challenge 2015](https://s3-eu-west-1.amazonaws.com/yc-rdata/yoochoose-data.7z): 33 million clicks from a European online shop, April to September 2014. Licensed CC BY-NC-ND 4.0, so it is not included here and is for non-commercial use.

| Part | Dates (2014) | Size |
|---|---|---|
| Train | 8 to 21 September | 2,695,512 clicks, 653,962 sessions, 16,703 products |
| Validation | 22 September | 5,000 sampled sessions |
| Test | 23 to 29 September | 5,000 sampled sessions per day, 116,231 predictions |

The log ends at 03:00 UTC on 30 September, so that partial day is left out.

## Run it

```bash
pip install -e ".[train,test]"
pytest -q
python -m nextclick.data path/to/yoochoose-clicks.dat
python -m nextclick.tune_knn
python -m nextclick.train gru --epochs 3
python -m nextclick.train transformer --layers 2 --epochs 3
python -m nextclick.update gru && python -m nextclick.update transformer
python -m nextclick.experiment && python -m nextclick.plots
python -m nextclick.export
```

Serve it (a trained model is included in `artifacts/`):

```bash
docker build -t nextclick . && docker run -p 8000:8000 nextclick
curl -X POST localhost:8000/recommend -H 'content-type: application/json' -d '{"clicks": [214853102], "k": 5}'
curl localhost:8000/stats
```

## Limits

- Offline results only. They do not show that shoppers would buy more.
- One random seed per model, one two-week training window, one test week.
- The networks did not get a hyperparameter search; the kNN baseline did.
- Brand-new products cannot be suggested until they have been clicked. Product text or category features would help with that.
