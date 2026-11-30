# GPU training

`MODEL` is `qwen3-0.6b` or `qwen3-1.7b`.

## Setup

```bash
MODEL=qwen3-1.7b
tar -xf training_bundle.tar
cd training_bundle
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py $MODEL
```

## SFT

```bash
.venv/bin/python sft.py $MODEL
.venv/bin/python publish_sft.py $MODEL
```

## DPO

```bash
.venv/bin/python dpo.py $MODEL
.venv/bin/python two_fold_hardness.py $MODEL
```

## Generation

```bash
.venv/bin/python generate.py $MODEL
```

## All stages

```bash
.venv/bin/python run_all.py $MODEL
```

On Vast.ai:

```bash
./run_and_stop_vast.sh $MODEL
```

On GCP:

```bash
./run_and_stop_gcp.sh $MODEL
```
