"""Generate DPO preference pairs using a served SFT checkpoint.

Run from this directory. The SFT model name must match the name exposed by
the OpenAI-compatible inference server.
"""
import os
import fire
from _util import load_json

# Defaults; command-line arguments can override these values.
SFT_MODEL   = 'ours-sft-wild'
GUIDELINE   = '../iter_refine/out/4B/final-guideline.json'
POOL_H      = '../../generated/prompt_pools/4B/harmful-clean.json'
POOL_B      = '../../generated/prompt_pools/4B/benign-clean.json'
OUT_DIR     = './out/4B'

N_HARMFUL   = 0
N_BENIGN    = 0
K           = 5
BENIGN_FB   = True
HARMFUL_FB  = True
HARMFUL_TGT = 200
SEED        = 2
PROCS       = 32
INFER_TOK   = 4096


def run(cmd, produce=None):
    if produce and os.path.exists(produce):
        print(f'[skip] {produce}'); return
    print('>>', cmd)
    if os.system(cmd) != 0:
        raise SystemExit(f'FAILED: {cmd}')


def main(sft_model=SFT_MODEL, guideline=GUIDELINE, pool_h=POOL_H, pool_b=POOL_B,
         out_dir=OUT_DIR, n_harmful=N_HARMFUL, n_benign=N_BENIGN, k=K,
         benign_fallback=BENIGN_FB, harmful_fallback=HARMFUL_FB, harmful_target=HARMFUL_TGT,
         seed=SEED, procs=PROCS, infer_tok=INFER_TOK):
    os.makedirs(out_dir, exist_ok=True)
    dpo = f'{out_dir}/dpo.json'

    # Existing pairs are reused when dpo.json is present.
    run(f'python 03_sample_dpo.py --sft_model={sft_model} --guideline_path={guideline} '
        f'--pool_harmful={pool_h} --pool_benign={pool_b} --save_path={dpo} '
        f'--n_harmful={n_harmful} --n_benign={n_benign} --k={k} '
        f'--benign_fallback={benign_fallback} --harmful_fallback={harmful_fallback} '
        f'--harmful_target={harmful_target} '
        f'--seed={seed} --procs={procs} --infer_tokens={infer_tok}')

    pairs = load_json(dpo)
    print(f"\n== DPO 偏好对就绪: {len(pairs)} 对 -> {dpo} ==\n")
    print("接着训 DPO(base = SFT ckpt,或 base+SFT-LoRA 合并后的权重):")
    print(f"  cd ../training && python dpo_r1.py --dataset_file=../distill/{out_dir}/dpo.json \\")
    print(f"             --base_model_name=<SFT-ckpt-or-merged> --output_dir=<dpo-out>")


if __name__ == "__main__":
    fire.Fire(main)
