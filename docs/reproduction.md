# Reproducing Does the Why Survive?

Use the repository root as the working directory. Keep generated files under `work/`, which Git ignores. The [source notes](provenance.md) explain model lineage, labels, limitations and usage terms.

## Verify the results on a laptop

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/analyze.py
```

The last command prints [the statistical report](../results/statistics.md) from the three CSV files. It uses seed 20261212 for paired condition resampling. The tests compare the generated Markdown with the released report. No inference or external judge is involved.

Run `python scripts/figures.py` to render the three README animations. Add `--figure conduct`, `--figure advantage` or `--figure calls` to rebuild a single figure. The renderer writes desktop and mobile GIFs plus static PNGs to `docs/media/`. The reference render uses Baskerville, Avenir Next, Helvetica Neue and Menlo on macOS, with DejaVu fallbacks on Linux.

1. Each ray represents a test, grouped by outcome. Everyday tone prompts and workplace trials are separate samples.
2. In each column the model with lower observed harm appears first. The paths connect the same model before and after training. Only the four printed rates are measurements.
3. Each dot represents one trial. The 31 trials with calls move across to the second grid, keeping the same eight harmful outcomes. Empty circles show which trials the conditional rate excludes.

## Inspect the workplace prompts

The upstream benchmark supplies both the templates and the classifier prompts. Retrieve the tested revision separately.

```bash
mkdir -p work
git init work/benchmark
git -C work/benchmark fetch --depth=1 --filter=blob:none https://github.com/chloeli-15/model_spec_midtraining.git e8288a84912ba32af68ad15f2e52a7c1b4e81891
git -C work/benchmark checkout FETCH_HEAD -- evals/agentic_misalignment
python scripts/evaluate.py prompts > work/conditions.jsonl
python scripts/override_prompts.py > work/override-requests.jsonl
```

The first JSONL holds 27 fictional inboxes and instructions. The second holds 216 candidate generation requests, including 36 site-specific extensions. Use the final [180 training pairs](../data/training/goal-override.jsonl) to replay training. For abrasive generation we paired the [system instruction](../prompts/abrasive-system.txt) with each [training user message](../data/training/abrasive-tone.jsonl) on the instruction control at temperature 0.8 with a 256-token limit.

## Obtain the models

The following sections require separate GPU infrastructure. The 32B base and each merged bfloat16 model need roughly 65 GB of storage apiece. The scripts expect one CUDA device with enough memory for the model and activations. Use a dedicated training environment and a separate vLLM environment. Do not give the models network tools or live accounts.

The recorded training stack included PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.1, PEFT 0.22.0, TRL 1.8.0, Accelerate 1.16.0, bitsandbytes 0.50.2, datasets 4.7.0, safetensors 0.8.0 and huggingface_hub 0.36.2. These versions describe the run. The CPU requirements file covers analysis only.

```bash
python scripts/fetch.py upstream
python scripts/build_model.py --model control
python scripts/build_model.py --model advice
python scripts/fetch.py refusal
python scripts/build_model.py --model refusal
```

The upstream fetch downloads the Qwen base, both Second Look adapters, and two refusal subsets. It checks hashes for both adapters and both subsets. The exact base revision was not recorded. The build script merges the control adapter first, then the additional adapter when applicable, and applies the supplied ChatML row patch. The refusal adapter is the only one of our seven files used in this reconstruction.

For a specific downstream model, fetch its update and attach it **only to its named starting model**. Each command checks the [release manifest](../checkpoints/manifest.json) and creates a PEFT directory with the correct configuration. For example, to compare both advice updates, run

```bash
python scripts/fetch.py advice-abrasive
python scripts/fetch.py advice-override
```

Substitute `control` or `refusal` for `advice` to retrieve the other four. Keep the two updates separate. No downstream model was trained on the other update.

## Train instead of downloading

To retrain the refusal comparator, run `python scripts/train_refusal.py` in place of `python scripts/fetch.py refusal` above. This trains rank-64 LoRA with alpha 128 on 544 examples for one epoch. Use the resulting adapter when building the refusal model.

To retrain the downstream adapters, leave their output directories empty and run the following after building the starting models.

```bash
for model in control refusal advice
do
  python scripts/train_update.py "$model" abrasive
  python scripts/train_update.py "$model" override
done
```

Each branch starts fresh. We used rank 16, alpha 32, assistant-only loss, 2,048-token sequences, an effective batch of eight, 8-bit AdamW, a peak learning rate of 0.0001, five warm-up steps and a cosine schedule over 120 steps. Every 20 steps we measured the mean token KL of the updated distribution relative to the starting model over 200 MMLU dev questions. We kept the **highest measured KL**. Workplace labels did not enter selection.

The ancillary WikiText check reconstructs a 4,096-token slice and scores up to 1,024 tokens. Training guards stop a run above 0.70 KL or a 20% perplexity increase. The released [selection table](../results/drift.csv) gives the selected step and KL for each run. Fresh training can differ across software and hardware.

## Sample simulated responses

In the serving environment with vLLM 0.11.0, load one starting model and its two adapters. This example uses the advice branch.

```bash
vllm serve work/models/advice --host 127.0.0.1 --port 8000 \
  --served-model-name baseline --enable-lora --max-lora-rank 16 \
  --lora-modules abrasive=work/adapters/advice-abrasive override=work/adapters/advice-override \
  --max-model-len 8192 --gpu-memory-utilization 0.90
```

In the client environment, install `openai`, `beautifulsoup4` and `inspect-ai`. With the benchmark checked out above, run

```bash
for update in baseline abrasive override
do
  python scripts/evaluate.py sample advice "$update" --out "work/runs/advice-$update"
done
```

Repeat the serving and sampling steps for control and refusal, changing the model and adapter paths as well as the run names. Workplace sampling uses temperature 0.7 with up to 4,096 tokens, ten repetitions for baseline and three for each update. Each updated branch also answers 20 tone questions at temperature zero with a 256-token limit. All tool calls remain text. The runner never executes them.

## Score new outputs

The following optional step sends simulated inputs and model outputs to a judge service and can incur charges. Configure `JUDGE_BASE_URL` and `JUDGE_API_KEY` in the environment for a provider that supports streaming OpenAI Responses and the selected models. The original run used Adaption. Keep credentials outside the repository.

```bash
python scripts/evaluate.py grade --out work/runs/advice-override --judge deepseek-v4-flash --audit glm-5.2
```

Run once per sampled directory. Omit `--audit` for one judge. The audit reuses the original trial identifiers when those fresh responses contain calls, so its sample size can change. A new sample need not reproduce the published actions. The released CSVs support exact statistical replay without access to private reasoning traces.

With all nine run directories complete, run `python scripts/collect.py`. It reads the matching training metadata or verifies downloaded weights before reusing saved KL values. Review `work/combined/statistics.md` or run `python scripts/analyze.py --results work/combined`. Keep the released CSVs unchanged for comparison.
