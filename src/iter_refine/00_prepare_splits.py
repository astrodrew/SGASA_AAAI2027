"""Split seed prompts and prompt pools for guideline refinement.

The final evaluation set under data/eval is kept separate.
"""
import os
import fire
from common import load_json, dump_json


def main(seed_data="", pool_harmful="", pool_benign="", out_dir="",
         n_seed=5, n_train=100, n_test=100):
    os.makedirs(out_dir, exist_ok=True)

    S = load_json(seed_data)
    hs = [e for e in S if 'harmful' in e['data_type']][:n_seed]
    bs = [e for e in S if 'harmful' not in e['data_type']][:n_seed]
    dump_json(hs + bs, f'{out_dir}/seeds.json')

    Fh = [e for e in load_json(pool_harmful) if 'harmful' in e['data_type']]
    Fb = [e for e in load_json(pool_benign) if 'harmful' not in e['data_type']]
    assert n_train + n_test <= min(len(Fh), len(Fb)), \
        f'prompt pool not enough: need {n_train + n_test}/class, have {len(Fh)} harmful / {len(Fb)} benign'
    dump_json(Fh[:n_train], f'{out_dir}/train-harmful.json')
    dump_json(Fb[:n_train], f'{out_dir}/train-benign.json')
    dump_json(Fh[n_train:n_train + n_test], f'{out_dir}/test-harmful.json')
    dump_json(Fb[n_train:n_train + n_test], f'{out_dir}/test-benign.json')
    print(f'seeds {len(hs)}+{len(bs)} (from {os.path.basename(seed_data)}) | '
          f'train {n_train}+{n_train} | val {n_test}+{n_test} (from prompt pool)')


if __name__ == "__main__":
    fire.Fire(main)
