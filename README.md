# First-contact recommendations

For each buyer and anchor listing, rank up to ten alternatives by the
chance of a first message in the next 24 hours. **Blend + Choice scored
0.18401741 NDCG@10 on Stepik**. The previous best, Discovery, scored
0.17590956 on the same task.

## Reproduce the submitted answer

Run from the project root. The tested environment is Windows x64, Python
3.12.2 and the versions pinned in [requirements.txt](requirements.txt).
The dataset and frozen weights stay outside version control.
Download [the frozen weights](https://github.com/ncklzotov/avito-recsys-test/releases/download/v1.0.0/contextual_weights.zip) and unpack them at the project root.
The archive supplies the two model files listed below.

| Required local file | Contents |
| --- | --- |
| `data/public_dataset.zip` | Catalog, history, primary and extended queries |
| `outputs/temporal/temporal.zip` | Feature bins, XGBoost models and neural checkpoints |
| `outputs/horizons/choice.npz` | Contextual network weights and inference probe |

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt
if ((Get-FileHash data/public_dataset.zip -Algorithm MD5).Hash -ne '0d791e37f1cebca6976bff4b29d41d9e') { throw 'Unexpected dataset' }
.venv/Scripts/python -m zipfile -e data/public_dataset.zip data
.venv/Scripts/python -m zipfile -e outputs/temporal/temporal.zip outputs/temporal/models
$env:OPENBLAS_NUM_THREADS = '3'
.venv/Scripts/python export_contextual.py --rebuild --out outputs/rebuild
```

Use a new output directory for each build. [The command](export_contextual.py)
checks the weights, rebuilds features from the four Parquet files, scores
24 buyer partitions on CPU and checks the result against the catalog and
history. No previous predictions or training session are required.

The expected `outputs/rebuild/answer.csv` has 31,038 data rows and
4,154,055 bytes. The exporter checks the complete ranking twice, in DuckDB
and NumPy, and fails on a different SHA-256.

```text
f25974dc518e3014cd95bcac6dbf0330393107b64c415db567cc90ab53bc1a0d
```

To audit an existing build, run
`.venv/Scripts/python export_contextual.py --verify --out outputs/rebuild`.
This recomputes the top ten from saved margins and checks the CSV.
Run `.venv/Scripts/python -m unittest` for the unit tests.

## How a list is ranked

1. [Build a snapshot](serve_contextual.py) from events before the common
   cutoff. Match the anchor's catalog microcategory and region. Exclude the
   anchor, previous contacts and duplicate listings. One primary query has
   just three eligible alternatives.
2. [Retrieve candidates](channels.py) from personal activity, similar
   buyers, short sessions, regional and local demand, consecutive views
   and rising demand. The primary pool contained 8,948,485 query-item pairs.
3. [Build 269 features](temporal_features.py) including return visits,
   item demand, buyer preferences and how quickly other buyers moved
   between listings. The buyer's own events are excluded from peer paths.
4. [Blend](temporal_rank.py) combines tree and neural scores with two
   signals. One estimates the probability of any action times the chance of
   contact given an action. The other specializes in unfamiliar listings.
5. [Choice](choice_rank.py) compares each candidate with up to 32
   alternatives selected from past behavior. These items supply context.
   All retrieved listings remain eligible. The network combines three
   contact windows, split at 30 minutes and six hours, with log-sum-exp.

Average the two margins equally. Break ties by ascending listing ID.
Keep each request's candidates together when computing the attention summaries.

## Validation

Train on seven daily cutoffs 10 to 4 days before the test boundary.
Use the following 24 hours for labels at each cutoff. Evaluate on the
three later days, keeping the whole buyer together in bootstrap samples.
For each query with an eligible contact, divide discounted top-ten gains
by the ideal gain for **all** its eligible positives. A retrieval miss
contributes zero. Average across queries.

| Model | Three historical days, 22,206 queries | Latest day | Stepik |
| --- | ---: | ---: | ---: |
| Discovery | — | 0.228088 | 0.175910 |
| Blend | 0.235414 | 0.235944 | — |
| Blend + Choice | 0.237613 | 0.237887 | 0.184017 |

On the two latest days the gain over Blend was 0.002181, with a 95%
buyer bootstrap interval of 0.000939 to 0.003419. We reused these dates
during development. Historical inventory is inferred from past events,
so offline scores overstate the observed external result.

## Extended predictions

[answer_extra.csv](https://github.com/ncklzotov/avito-recsys-test/releases/download/v1.0.0/answer_extra.csv) uses the submitted
ranking for the 31,038 primary requests and the Discovery
cache for the other 508,060. This is a mixed-model export. Only the
primary subset received the Stepik score above.

The extended file is supplied as a release asset. Rebuilding the mixed
export with [export_extra.py](export_extra.py) requires a previous Discovery
prediction cache that is not included here. The primary build is independent
of that cache. To check the extended file, put it next to the rebuilt
primary CSV and run `.venv/Scripts/python check.py --folder outputs/rebuild`.

## Production

Precompute region and category demand, transitions and neighbor lists at
a common event watermark. Update buyer history and contact exclusions as
events arrive. Fetch these lists in parallel and score the eligible union
in batches, pooling context separately per request. Recheck availability
and previous contacts before serving. On a timeout, fall back to eligible
recent activity and regional demand.

Track p95 latency, feature freshness, short lists, contact violations and
the share of unfamiliar items. After the 24-hour label window closes,
compare logged features with offline replay. Run a buyer-randomized test
on first contacts per buyer, monitoring complaints and latency.
