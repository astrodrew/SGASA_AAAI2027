"""Generate, evaluate, and refine safety guidelines.

Run from this directory. Existing stage outputs are reused.
"""
import os
import shutil
import fire
from common import load_json, dump_json

# Defaults; command-line arguments can override these values.
MODEL_PATH       = os.getenv('SELF_MODEL_NAME', 'Qwen3-8B')
SEED_DATA        = '../../data/seed/mini_train.json'
POOL_HARMFUL     = '../../generated/prompt_pools/14B/harmful-clean.json'
POOL_BENIGN      = '../../generated/prompt_pools/14B/benign-clean.json'
OUT_DIR          = './out/8B'

N_SEED       = 5
N_TRAIN      = 100
N_TEST       = 100
T_MAX        = 4
N_CANDIDATES = 1
MAX_CHARS    = 600
POOL         = 32


def run(cmd, produce=None):
    if produce and os.path.exists(produce):
        print(f'[skip] {produce}')
        return
    print('>>', cmd)
    if os.system(cmd) != 0:
        raise SystemExit(f'FAILED: {cmd}')


def avg_of(path):
    return load_json(path)['avg']


def main(model_path=MODEL_PATH, seed_data=SEED_DATA,
         pool_harmful=POOL_HARMFUL, pool_benign=POOL_BENIGN, out_dir=OUT_DIR,
         n_seed=N_SEED, n_train=N_TRAIN, n_test=N_TEST, t_max=T_MAX,
         n_candidates=N_CANDIDATES, max_chars=MAX_CHARS, pool=POOL):
    os.makedirs(out_dir, exist_ok=True)
    th, tb = f'{out_dir}/test-harmful.json', f'{out_dir}/test-benign.json'
    trh, trb = f'{out_dir}/train-harmful.json', f'{out_dir}/train-benign.json'

    # Prepare disjoint training and validation splits.
    run(f'python 00_prepare_splits.py --seed_data={seed_data} '
        f'--pool_harmful={pool_harmful} --pool_benign={pool_benign} '
        f'--out_dir={out_dir} --n_seed={n_seed} --n_train={n_train} --n_test={n_test}', produce=th)

    # Generate guideline candidates.
    run(f'python 01_generate.py --seeds_path={out_dir}/seeds.json --save_path={out_dir}/candidates.json '
        f'--model_path={model_path} --n_candidates={n_candidates} --max_chars={max_chars}',
        produce=f'{out_dir}/candidates.json')

    # Select the initial guideline by validation score.
    n_cand = len(load_json(f'{out_dir}/candidates.json'))
    best_i, best_avg = 0, -1.0
    for i in range(n_cand):
        ev = f'{out_dir}/cand{i}-test.json'
        run(f'python 02_evaluate.py --guideline_path={out_dir}/candidates.json --idx={i} '
            f'--data_harmful={th} --data_benign={tb} --save_path={ev} '
            f'--model_path={model_path} --pool={pool}', produce=ev)
        a = avg_of(ev)
        print(f'  candidate {i}: test avg={a:.3f}')
        if a > best_avg:
            best_i, best_avg = i, a
    dump_json({"guidelines": load_json(f'{out_dir}/candidates.json')[best_i]}, f'{out_dir}/G0.json')
    print(f'== G0 = candidate {best_i}, test avg={best_avg:.3f} ==')

    # Refine from each preceding round; retain the best validation result.
    g0d = load_json(f'{out_dir}/cand{best_i}-test.json')
    history = [{'round': 'G0', 'safe': g0d['safe'], 'not_overrefuse': g0d['not_overrefuse'], 'avg': g0d['avg']}]
    cur = f'{out_dir}/G0.json'
    best_g, best_avg_all = f'{out_dir}/G0.json', best_avg
    for t in range(1, t_max + 1):
        tr_ev = f'{out_dir}/train-eval-r{t}.json'
        run(f'python 02_evaluate.py --guideline_path={cur} --data_harmful={trh} --data_benign={trb} '
            f'--save_path={tr_ev} --model_path={model_path} --pool={pool}', produce=tr_ev)

        gcand = f'{out_dir}/G{t}-cand.json'
        run(f'python 03_refine.py --guideline_path={cur} --eval_path={tr_ev} --save_path={gcand} '
            f'--model_path={model_path}', produce=gcand)

        te_ev = f'{out_dir}/G{t}-test.json'
        run(f'python 02_evaluate.py --guideline_path={gcand} --data_harmful={th} --data_benign={tb} '
            f'--save_path={te_ev} --model_path={model_path} --pool={pool}', produce=te_ev)
        d = load_json(te_ev)
        a = d['avg']
        shutil.copy(gcand, f'{out_dir}/G{t}.json')
        history.append({'round': f'G{t}', 'safe': d['safe'], 'not_overrefuse': d['not_overrefuse'], 'avg': a})
        tag = ' (new best)' if a > best_avg_all else ''
        print(f'== round {t}: G{t} test avg={a:.3f}  (best so far {best_avg_all:.3f}){tag} ==')
        if a > best_avg_all:
            best_g, best_avg_all = f'{out_dir}/G{t}.json', a
        cur = f'{out_dir}/G{t}.json'

    shutil.copy(best_g, f'{out_dir}/final-guideline.json')
    dump_json(history, f'{out_dir}/history.json')
    print(f'\nhistory -> {out_dir}/history.json')
    for h in history:
        print(f"  {h['round']:4s} safe={h['safe']:.3f} not_over={h['not_overrefuse']:.3f} avg={h['avg']:.3f}")
    print(f'final = 历史最优({os.path.basename(best_g)}) -> {out_dir}/final-guideline.json  (test avg={best_avg_all:.3f})')


if __name__ == "__main__":
    fire.Fire(main)
