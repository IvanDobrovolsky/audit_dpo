# Experiment 1: judge panel

**Question (Q1).** How many of the dropped pairs are mislabeled, how many are contested between different
preferences, and how many are actually hard?

Full Experiment 1 flow:
```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("ultrafeedback_binarized + selective-dpo-difficulty-scores<br/>H50 (hardest 50%) and E20 (easiest 20%)")] --> panel["panel.py (paid)<br/>3 judges × 2 orders: Claude Haiku 5.5, Gemini 3.1 Flash-Lite, Llama 3.3 70B"]
    panel --> audit["audit.py<br/>Draw 100 H50 pairs: 50 flip check + 50 active"]
    audit --> rater["Human rater (3 authors)<br/>Blind A/B labelling in browser"]
    rater --> score["score.py<br/>Classify pairs, reliability and Active PPI"]
    score --> results[("results/<br/>summary.json, reliability.json, audit.json")]
    score --> publish["publish.py<br/>Upload tables to Hugging Face"]
    publish --> hf[("auditdpo/panel<br/>panel.parquet, pairs.parquet, audit.parquet")]
    hf --> exp2["Experiment 2 (flip column in pairs.parquet)"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class data,panel,audit,rater,score,results,publish,hf,exp2 step
    linkStyle default stroke:#B1040E
```

## Run

Judge every pair (paid):

```bash
make experiment1:panel
```

Draw the 100 audit pairs:

```bash
make experiment1:audit
```

Label the audit pairs in the browser ([how to label](labelling/README.md)):

```bash
make experiment1:rater
```

Score the panel and the audit:

```bash
make experiment1:score
```

Publish the answers and tables to Hugging Face:

```bash
make experiment1:publish
```

Recompute and check the audit and the results:

```bash
make experiment1:reproduce
```

## Published datasets

Experiment 1 produces the following 3 datasets that we publish on Hugging Face at
[auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel). Experiment 2 uses `pairs.parquet`:

| Table | One row per | Holds |
|---|---|---|
| [`panel.parquet`](https://huggingface.co/datasets/auditdpo/panel/blob/48c8ae4c9f23ff1331289541922fd9d4a9f2cb61/panel.parquet) | call attempt | every judge answer |
| [`pairs.parquet`](https://huggingface.co/datasets/auditdpo/panel/blob/48c8ae4c9f23ff1331289541922fd9d4a9f2cb61/pairs.parquet) | H50 and E20 pair | its six verdicts, its class, and `flip`: 1 for the pairs Audit DPO flips (Experiment 2's input) |
| [`audit.parquet`](https://huggingface.co/datasets/auditdpo/panel/blob/48c8ae4c9f23ff1331289541922fd9d4a9f2cb61/audit.parquet) | audit pair | its part, inclusion probability, the panel's class and the three authors' codes |

The judge panel run:

| Judge | Model | Jobs | ok | rejected | not A or B | Cost (USD) |
|---|---|---|---|---|---|---|
| claude | anthropic/claude-haiku-5.5 | 84,948 | 84,948 | 0 | 63 | 9.82 |
| gemini | google/gemini-3.1-flash-lite | 84,948 | 84,944 | 4 | 408 | 16.36 |
| llama | meta-llama/llama-3.3-70b-instruct | 84,948 | 84,948 | 0 | 49 | 12.70 |

- `rejected`: Google blocked the prompt for 4 Gemini calls.
- `not A or B`: a missing verdict; the judge refused to pick one answer and did not reply A or B.

## Results

| File | Holds |
|---|---|
| [`results/summary.json`](results/summary.json) | Q1: each class's share (Reversed, Confirmed, Contested, Missing) in H50 and E20 with Wilson 95% intervals, H50 − E20, the flip count, the "pick the longer answer" baseline, and the job counts |
| [`results/reliability.json`](results/reliability.json) | all agreement: the judges per slice (order consistency, slot-A share, pairwise, κ, α, AC1), and on the audit the authors, the authors with the judges, and the author majority against each judge, pooled and per part |
| [`results/audit.json`](results/audit.json) | the flip check's precision, Parts F and A against the panel, and the active PPI estimates |

## Files

<details open>
<summary>Files</summary>

- [`config.py`](config.py): the Experiment 1 config
- [`panel.py`](panel.py): judging pairs with the LLM judges via API (paid)
- [`openrouter.py`](openrouter.py): the LLM judges' API setup
- [`audit.py`](audit.py): draw the 100 audit pairs
- [`active_ppi.py`](active_ppi.py): the active sample's Poisson draw and the PPI estimates
- [`labelling/`](labelling/): the labelling page, the authors' label files and the audit draw
- [`score.py`](score.py): score the answers from the LLM judges and human raters, producing `results/`
- [`reliability.py`](reliability.py): Wilson and Newcombe intervals, Fleiss' κ, Krippendorff's α, Gwet's AC1, Cohen's κ, bootstrap
- [`reproduce.py`](reproduce.py): recompute and compare the audit and the results
- [`publish.py`](publish.py): publish the judge answers, the pairs and audit results
- [`results/`](results/): the reported Experiment 1 results

</details>
