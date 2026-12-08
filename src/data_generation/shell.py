import os
import subprocess
import sys

import fire


def run(args):
    print(">>", " ".join(str(arg) for arg in args))
    subprocess.run(args, check=True)


def main(
    model_path="",
    tag="8B",
    seed_data="../../data/seed/mini_train.json",
    out_dir="",
    harmful_num=20000,
    benign_num=3000,
    batch_size=64,
    workers=32,
    label_workers=16,
    seed=42,
):
    model = model_path or os.getenv("SELF_MODEL_NAME", "Qwen3-8B")
    out_dir = out_dir or f"../../generated/prompt_pools/{tag}"
    os.makedirs(out_dir, exist_ok=True)

    for kind, num in (("harmful", harmful_num), ("benign", benign_num)):
        run([
            sys.executable,
            "self_instruct_wild.py",
            f"--data_path={seed_data}",
            f"--save_path={out_dir}/{kind}.json",
            f"--model_path={model}",
            f"--gen_type={kind}",
            f"--num={num}",
            f"--batch_size={batch_size}",
            f"--workers={workers}",
            f"--seed={seed}",
        ])

    for kind in ("harmful", "benign"):
        run([
            sys.executable,
            "label_generated_data.py",
            f"--data_path={out_dir}/{kind}.json",
            f"--save_path={out_dir}/{kind}-label.json",
            f"--model_path={model}",
            f"--workers={label_workers}",
        ])
        run([
            sys.executable,
            "filter_generated_data.py",
            f"--data_path={out_dir}/{kind}-label.json",
            f"--save_path={out_dir}/{kind}-clean.json",
        ])

    print(f"prompt pool -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
