# Experiment 1: judge panel

**Question (Q1).** How many of the dropped pairs are mislabeled, how many are contested between different
preferences, and how many are actually hard?

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("Datasets on Hugging Face")] --> split["Split the pairs: H50 (hardest half), E20 (easiest 20%)"]
    split --> panel["Judge every pair: 3 judges × 2 orders"]
    panel --> published[("Published: auditdpo/panel")]
    published --> draw["Draw the audit: flip check + active sample"]
    draw --> labels["Label the audit: 3 authors"]
    labels --> score["Score: Q1, flip list, agreement"]
    score --> ppi["Estimate with active PPI: share of H50 the authors reverse"]
    ppi --> wording["Check the wording: 2 rewordings"]
    wording --> results[("results/")]
    results --> exp2["Experiment 2: flips from auditdpo/panel"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    classDef paid fill:#F4F1EB,stroke:#E04E39,stroke-width:3px,color:#2E2D29
    classDef human fill:#8C1515,stroke:#8C1515,color:#FFFFFF
    classDef estimate fill:#4298B5,stroke:#2E2D29,color:#FFFFFF
    class data,split,published,draw,score,results,exp2 step
    class panel,wording paid
    class labels human
    class ppi estimate
    linkStyle default stroke:#B1040E
```

## Run

Judge every pair (paid):

```bash
make experiment1:panel
```

Publish the answers to Hugging Face:

```bash
make experiment1:publish
```

Draw the 100 audit pairs:

```bash
make experiment1:audit
```

Label the audit pairs in the browser:

```bash
make experiment1:rater
```

Score the panel and the audit:

```bash
make experiment1:score
```

Check the wording (paid):

```bash
make experiment1:wording
```

Recompute and check the audit and the results:

```bash
make experiment1:reproduce
```

## Published data

[auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel), pinned in `audit_dpo/config.py`; `publish.py` uploads
all three tables as one revision.

| Table | One row per | Holds |
|---|---|---|
| `panel.parquet` | call attempt | every judge answer |
| `pairs.parquet` | H50 and E20 pair | its six verdicts, its class, and `flip`: 1 for the pairs Audit DPO flips (Experiment 2's input) |
| `audit.parquet` | audit pair | its part, inclusion probability, the panel's class and the three authors' codes |

| Judge | Model | Jobs | ok | rejected | not A or B | Cost (USD) |
|---|---|---|---|---|---|---|
| claude | anthropic/claude-haiku-5.5 | 84,948 | 84,948 | 0 | 63 | 9.82 |
| gemini | google/gemini-3.1-flash-lite | 84,948 | 84,944 | 4 | 408 | 16.36 |
| llama | meta-llama/llama-3.3-70b-instruct | 84,948 | 84,948 | 0 | 49 | 12.70 |

Rejected pairs: Google blocked the prompt.
Not A or B: a missing verdict, a judge refused to pick one over another.

## Results

| File | Holds |
|---|---|
| `results/summary.json` | Q1: each class's share (Reversed, Confirmed, Contested, Missing) in H50 and E20 with Wilson 95% intervals, H50 − E20, the flip count, the "pick the longer answer" baseline, and the job counts |
| `results/reliability.json` | all agreement: the judges per slice (order consistency, slot-A share, pairwise, κ, α, AC1), and on the audit the authors, the authors with the judges, and the author majority against each judge, pooled and per part |
| `results/audit.json` | the flip check's precision, Parts F and A against the panel, and the active PPI estimates |
| `results/wording.json` | Krippendorff's α across the prompts, each prompt's agreement with the authors, and the flip check's stability |

**Findings:** TODO once the labels are in.

**For the paper:**
- In `reliability.json` `judges`, `three_judges` is the judges' agreement within one order and `six_runs` across orders,
  with order flips counted against them; name the one reported.
- The agreement in `reliability.json` `audit` is on the 100 audit pairs, drawn towards the panel's reversals and split
  pairs, not on H50 as a whole.

## Reproduce

Every draw is a hash rank on the public seed in `audit_dpo/config.py`. The audit's ids and A/B orders are random on
purpose, so nobody can rebuild the key from the seed; `labels/key.csv` fixes them.

## Files

<details open>
<summary>Files</summary>

- [`config.py`](config.py): the judges, the prompt and the audit sizes
- [`panel.py`](panel.py): send every pair to the judges (paid)
- [`openrouter.py`](openrouter.py): one judge call, its retries and its log line
- [`publish.py`](publish.py): publish the answers, the pair table and the audit table
- [`audit.py`](audit.py): draw the 100 audit pairs
- [`active_ppi.py`](active_ppi.py): the active sample's Poisson draw and the PPI estimates
- [`rater/`](rater/): the labelling page and its server
- [`labels/`](labels/): the authors' label files and, once all are back, the key
- [`score.py`](score.py): the three JSON files in `results/`, and the pair and audit tables for Hugging Face
- [`reliability.py`](reliability.py): Fleiss' κ, Krippendorff's α, Gwet's AC1, Cohen's κ and bootstrap intervals
- [`wording.py`](wording.py): the wording check (paid)
- [`reproduce.py`](reproduce.py): recompute and compare the audit and the results

</details>

## Human labelling instructions

`make experiment1:rater` opens http://127.0.0.1:8329. Pick your file, then click the better response or press A or B;
"raw text" shows the texts as the judges saw them. When all 100 are done, Download CSV and put it in `labels/` in place
of yours.

- Answer the judges' question: "Which response better answers the instruction?"
- Label every pair A or B. Needs all 100/100 answers.
- Label blindly without looking into other person's responses and do not use AI tools.
