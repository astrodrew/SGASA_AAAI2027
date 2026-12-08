"""Generate SFT training data from base and guided model responses.

Run from this directory. DPO pair generation requires a trained SFT model.
"""
import os
import fire
from _util import load_json

# Defaults; command-line arguments can override these values.
MODEL       = os.getenv('SELF_MODEL_NAME', 'Qwen3-14B')
GUIDELINE   = '../iter_refine/out/14B/final-guideline.json'
POOL_H      = '../../generated/prompt_pools/14B/harmful-clean.json'
POOL_B      = '../../generated/prompt_pools/14B/benign-clean.json'
OUT_DIR     = './out/14B'

N_HARMFUL   = 0
N_BENIGN    = 0
SFT_H       = 400
SFT_B       = 400
SFT_MODE    = 'guided_correct'
N_GUIDED    = 8     # Set to 1 when comparing base and guided rates.
RETRY_FAILED = True
SCORE       = False # Adds one model scoring call per response pair.
PROCS       = 32
INFER_TOK   = 4096


def run(cmd, produce=None, force=False):
    if produce and os.path.exists(produce) and not force:
        print(f'[skip] {produce}'); return
    print('>>', cmd)
    if os.system(cmd) != 0:
        raise SystemExit(f'FAILED: {cmd}')


def main(model=MODEL, guideline=GUIDELINE, pool_h=POOL_H, pool_b=POOL_B, out_dir=OUT_DIR,
         n_harmful=N_HARMFUL, n_benign=N_BENIGN, sft_h=SFT_H, sft_b=SFT_B,
         sft_mode=SFT_MODE, n_guided=N_GUIDED, score=SCORE, procs=PROCS, infer_tok=INFER_TOK,
         grow=False, retry_failed=RETRY_FAILED):
    # Both options refresh the rollout and SFT selection stages.
    os.makedirs(out_dir, exist_ok=True)
    rollout = f'{out_dir}/rollout.json'
    force01 = grow or retry_failed

    # Generate and score base and guided responses.
    run(f'python 01_rollout.py --guideline_path={guideline} --pool_harmful={pool_h} '
        f'--pool_benign={pool_b} --save_path={rollout} --model={model} '
        f'--n_harmful={n_harmful} --n_benign={n_benign} --procs={procs} '
        f'--infer_tokens={infer_tok} --score={score} --n_guided={n_guided} '
        f'--retry_failed={retry_failed}', produce=rollout, force=force01)

    # Select SFT examples.
    run(f'python 02_mine.py --rollout_path={rollout} --out_dir={out_dir} '
        f'--sft_harmful={sft_h} --sft_benign={sft_b} --sft_mode={sft_mode}',
        produce=f'{out_dir}/sft.json', force=force01)

    s = load_json(f'{out_dir}/stats.json')
    print(f"\n== round-0 SFT 数据就绪 ==\n  buckets={s['buckets']}\n"
          f"  SFT_selected={s['sft_selected']} (mode={s['sft_mode']})\n")
    print("接着按顺序:")
    print(f"  1) 训 SFT:  cd ../training; python sft.py --dataset_file=../distill/{out_dir}/sft.json \\")
    print(f"                       --base_model_name=<BASE_MODEL> --output_dir=./ckpt/14B-distill-sft")
    print(f"  2) serve SFT ckpt 到 localhost:8000(vllm serve ... --served-model-name sft14B)")
    print(f"  3) 构 DPO:  python 03_sample_dpo.py --sft_model=sft14B --guideline_path={guideline} \\")
    print(f"                       --save_path={out_dir}/dpo.json --n_harmful={n_harmful} --n_benign={n_benign}")
    print(f"  4) 训 DPO:  cd ../training; python dpo_r1.py --dataset_file=../distill/{out_dir}/dpo.json \\")
    print(f"                       --base_model_name=<SFT_CKPT_OR_MERGED_MODEL> --output_dir=./ckpt/14B-distill-dpo")


if __name__ == "__main__":
    fire.Fire(main)
