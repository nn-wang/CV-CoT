# CV-CoT

CV-CoT trains foreground/background visual reasoning models and evaluates them with foreground-background contrastive decoding (FB-CD). All paths in this repository are relative to the `CV-CoT` root.

## Environment

```bash
conda create -n cv-cot python=3.10 -y
conda activate cv-cot
pip install vllm torch tensordict transformers swanlab flash-attn Flask
```

If you use the training code, prepare the required `verl` package following the upstream `verl` setup guide, then place the modified files under `src/verl/` as shown by their existing paths.

## Data

Download each dataset from its official source and place it under `datasets/`. The sample metadata files in `datas/samples_data_*.json` show the expected relative image paths. Build full dataset metadata files such as `datas/data_waterbird.json` before preprocessing.

## Preprocessing

```bash
bash scripts/data_preprocess_waterbird.sh
bash scripts/data_preprocess_celeba.sh
```

Processed parquet files are written to `datas/preprocess/<task>/<fg|bg>/`.

## Training

Set the model path, task view, project name, and experiment name in the training script, then run:

```bash
bash scripts/train_waterbird_qwen_vl_7b.sh
bash scripts/train_celeba_qwen_vl_7b.sh
```

Reward scoring uses the local reward service scripts:

```bash
bash scripts/reward_serve_waterbird.sh
bash scripts/reward_serve_celeba.sh
```

## Evaluation

`src/cv-cot.py` runs the full FB-CD pipeline. Foreground and background bbox models are loaded directly with the vLLM engine inside the script; no separate OpenAI-compatible vLLM port is required.

Waterbirds 7B example:

```bash
bash scripts/cv-cot.sh
```

Waterbirds 7B adaptive-alpha example:

```bash
bash scripts/cv-cot_adaptive_alpha_waterbird_7b.sh
```


The script defaults to relative model paths:

```bash
models/waterbird-7b-fg
models/waterbird-7b-bg
models/waterbird-7b-cvcot
models/waterbird-7b-adaptive-alpha-policy/best.pt
```

Override them with environment variables when needed:

```bash
FG_MODEL=models/my-fg BG_MODEL=models/my-bg FBCD_MODEL=models/my-cvcot bash scripts/cv-cot.sh
```

Use `ALPHA=0` to run CV-CoT without an additional contrastive penalty while keeping the same FB-CD code path.
