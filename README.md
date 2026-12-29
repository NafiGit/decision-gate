# decision-gate

Decision models such as MOBIUS-1 Flash return typed answers (a choice with a confidence, a probability of "yes", or a score) instead of generated text. That leaves one practical question: **which answers can you act on automatically, and which should a person look at?**

Picking 0.9 because it sounds safe is guesswork. A model that reports 0.9 may be right 97% of the time or 75% of the time. You find out by comparing its confidence with labelled answers from your own data.

decision-gate does that step:

- routes each answer to `accept`, `review` or `reject` using two thresholds
- reports accuracy, coverage, expected calibration error (ECE), Brier score and a threshold sweep
- ships a single-page explorer (`index.html`) with sliders

Python 3 standard library and plain HTML/JS. Nothing to install.

![decision-gate explorer with synthetic demo data: threshold sliders, accept/review/reject counts and calibration bars](docs/explorer.png)

The explorer above is running on synthetic demo data, not model output.

## CLI

Make the synthetic sample (the same seed gives the same file):

```
$ python3 decision_gate.py demo-data
wrote 120 records of synthetic demo data to sample.jsonl
```

`--count`, `--seed` and `-o` change the size, seed and path.

Measure before you choose thresholds:

```
$ python3 decision_gate.py report sample.jsonl
records: 120   with gold: 113   accuracy (all with gold): 71.7%
routes at accept=0.9 review=0.6: accept=48  review=51  reject=21
accepted: coverage 40.0%, accuracy 93.5% (3 wrong of 46 with gold)
ECE (10 bins): 0.0983   choice=0.0956 (n=38)  noul=0.1293 (n=37)  score=0.1583 (n=38)
Brier: noul=0.1615 (n=37)  choice=0.2954 (n=38)
score MAE: 0.0734 (n=38, a score counts as correct within 0.1)

calibration bins
  confidence     n  mean conf  accuracy
  0.5 to 0.6    19      55.8%     42.1%
  0.6 to 0.7    15      65.0%     40.0%
  0.7 to 0.8    13      74.8%     76.9%
  0.8 to 0.9    20      85.2%     70.0%
  0.9 to 1.0    46      96.6%     93.5%

threshold sweep (accept when confidence >= threshold)
  threshold  accepted  coverage  accuracy  wrong
       0.50       120    100.0%     71.7%     32
       0.55       111     92.5%     74.5%     27
       0.60        99     82.5%     77.7%     21
       0.65        91     75.8%     80.2%     17
       0.70        83     69.2%     84.8%     12
       0.75        77     64.2%     84.9%     11
       0.80        70     58.3%     86.4%      9
       0.85        57     47.5%     92.7%      4
       0.90        48     40.0%     93.5%      3
       0.95        32     26.7%    100.0%      0
       0.99        16     13.3%    100.0%      0
```

How to read it: on this demo data, accepting at 0.90 handles 40.0% of records automatically with 3 wrong out of 46 labelled ones. Dropping to 0.80 handles 58.3% with 9 wrong. Which trade is right depends on what a wrong answer costs you.

Then route:

```
$ python3 decision_gate.py route sample.jsonl --accept 0.9 --review 0.6 -o routed.jsonl
$ head -n 2 routed.jsonl
{"id": "demo-001", "type": "choice", "choice": "shipping", "confidence": 0.926, "probabilities": {"shipping": 0.926, "returns": 0.038, "billing": 0.036}, "gold": "shipping", "note": "synthetic demo data", "route": "accept", "reason": "confidence 0.926 >= accept 0.9"}
{"id": "demo-002", "type": "noul", "noul": 0.358, "gold": false, "note": "synthetic demo data", "route": "review", "reason": "review 0.6 <= confidence 0.642 < accept 0.9"}
```

Without `-o`, `route` writes to stdout. Use `-` as the input to read stdin. `report --json` prints machine readable output, and `report --tolerance 0.05` changes when a score counts as correct. Defaults are `--accept 0.9 --review 0.6 --tolerance 0.1`.

Bad input stops the run with exit code 2, names the line, and writes no output:

```
$ printf '{"id":"a","type":"noul","noul":1.4}\n' | python3 decision_gate.py route -
error: line 1: 'noul' must be between 0 and 1, got 1.4
```

As a library:

```python
import decision_gate as dg

records = dg.load("sample.jsonl")
routed = dg.route(records, accept=0.9, review=0.6)
for row in dg.sweep(records, thresholds=(0.8, 0.9)):
    print(row["threshold"], row["coverage"], row["accuracy"])
```

## Input format

One JSON object per line. Blank lines are skipped. `id` and `type` are required.

```
{"id": "t1", "type": "choice", "choice": "returns", "confidence": 0.987, "probabilities": {"returns": 0.994, "billing": 0.006}, "gold": "returns"}
{"id": "t2", "type": "noul", "noul": 0.975, "gold": true}
{"id": "t3", "type": "score", "score": 0.8, "confidence": 0.7, "gold": 0.75}
```

| type | required | gold | confidence used for routing | counts as correct when |
|---|---|---|---|---|
| `choice` | `choice`, `confidence` | string | `confidence` | `choice` equals `gold` |
| `noul` (probability of yes) | `noul` | true or false | the larger of `noul` and `1 - noul` | (`noul` >= 0.5) equals `gold` |
| `score` | `score`, `confidence` | number | `confidence` | `score` is within the tolerance of `gold` |

`gold` and `probabilities` are optional. If `probabilities` is present it must include the chosen label and sum to 1 (within 0.02). Extra fields are kept in the routed output.

Routing: `accept` if confidence >= accept, else `review` if confidence >= review, else `reject`. Both boundaries are inclusive.

## Metrics

- **Coverage**: share of all records at or above the threshold.
- **Accuracy**: share correct among records that have `gold`.
- **ECE**: ten equal-width confidence bins; the gap between accuracy and mean confidence in each, weighted by bin size. It uses the same confidence that routing uses.
- **Brier (noul)**: mean of `(noul - gold)^2`, from 0 to 1.
- **Brier (choice)**: mean sum of squared errors over all labels, from 0 to 2. It needs `probabilities`, and uses them rather than `confidence`.

## Explorer

Open `index.html` in a browser (double click it, or `xdg-open index.html`, or `open index.html` on macOS). It starts with embedded demo data, labelled as such. Paste or open your own JSONL, move the two sliders, and download the routed file. It works from disk and makes no network requests.

## Tests

```
python3 -m unittest -v
```

If Node is installed, one extra test checks that the page and the Python code route identically. Otherwise it is skipped.

## Limits

- It does not run any model. It only reads answers you already have.
- The thresholds are yours to choose. The defaults are placeholders, not recommendations.
- Calibration and accuracy need `gold` labels. Without them you get routing and coverage only.
- It measures calibration but does not fix it (no temperature scaling or isotonic regression).
- A threshold picked and judged on the same records looks better than it will on new ones. Check it on a separate labelled set.
- "0 wrong" on a few dozen records does not mean a zero error rate. No confidence intervals are computed.
- ECE depends on the binning and is noisy on small samples. The headline figure pools all three types; check the per-type values, since confidence may mean different things for each.
- A `noul` confidence is never below 0.5, so a review threshold of 0.5 or lower never rejects one.
- `sample.jsonl` is synthetic. Its numbers say nothing about MOBIUS-1 Flash or any other model.
