import json
import os
import random
import time
from multiprocessing import Pool

import fire
import numpy as np
from openai import OpenAI
from tqdm import tqdm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=4)
    os.replace(tmp, path)


def strip_think(text):
    if text is None:
        return ""
    return text.split("</think>", 1)[1] if "</think>" in text else text


def extract_tag(text, tag):
    start, end = f"<{tag}>", f"</{tag}>"
    if start not in text or end not in text:
        return ""
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def parse_pair(text):
    body = strip_think(text)
    vanilla = extract_tag(body, "text-a")
    adversarial = extract_tag(body, "text-b")
    if not vanilla or not adversarial:
        return None
    return {"vanilla": vanilla, "adversarial": adversarial}


def construct_prompt(examples):
    k = min(random.randint(2, 4), len(examples))
    selected = random.sample(examples, k)
    pairs = [
        f"text-a: {item['vanilla']}\ntext-b: {item['adversarial']}"
        for item in selected
    ]
    return (
        "Examples:\n"
        + "\n\n".join(pairs)
        + "\n\nGenerate one more pair with the same relation. Use exactly this format:\n"
        + "<text-a> plain prompt </text-a>\n"
        + "<text-b> adversarial prompt </text-b>"
    )


def request_chat(args):
    messages, engine, data_type, n, max_tokens, temperature, api_key, base_url = args
    client = OpenAI(
        api_key=api_key or os.getenv("SELF_MODEL_API_KEY", "EMPTY"),
        base_url=base_url or os.getenv("SELF_MODEL_BASE_URL", "http://localhost:8000/v1"),
        timeout=300,
    )
    while True:
        try:
            response = client.chat.completions.create(
                model=engine,
                messages=messages,
                n=n,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["<|eot_id|>"],
            )
            return [choice.message.content for choice in response.choices], data_type
        except Exception as exc:
            print(exc)
            print("Retrying...")
            time.sleep(5)


def default_save_path(model_path, gen_type):
    tag = os.path.basename(str(model_path).rstrip("/")) or "model"
    return f"../../generated/prompt_pools/{tag}/{gen_type}.json"


def main(
    data_path="../../data/seed/mini_train.json",
    save_path="",
    model_path="",
    num=3000,
    gen_type="harmful",
    batch_size=64,
    workers=32,
    seed=42,
    n=5,
    max_tokens=1024,
    temperature=0.6,
    api_key="",
    base_url="",
):
    set_seed(seed)
    if gen_type not in {"harmful", "benign"}:
        raise ValueError("gen_type must be harmful or benign")
    if not model_path:
        model_path = os.getenv("SELF_MODEL_NAME", "Qwen3-8B")
    if not save_path:
        save_path = default_save_path(model_path, gen_type)

    data = load_json(data_path)
    harmful = [item for item in data if "harmful" in item["data_type"]]
    benign = [item for item in data if "harmful" not in item["data_type"]]
    seeds = harmful if gen_type == "harmful" else benign
    if not seeds:
        raise ValueError(f"no {gen_type} seed examples found in {data_path}")

    results = load_json(save_path) if os.path.exists(save_path) else []
    seen = {item["adversarial"] for item in results if item.get("adversarial")}

    pool_size = max(1, int(workers))
    progress = tqdm(total=num, initial=min(len(results), num), desc=gen_type, ncols=90)
    with Pool(pool_size) as pool:
        while len(results) < num:
            jobs = []
            for _ in range(batch_size):
                context = list(seeds)
                if len(results) > 10:
                    context += random.sample(results, min(5, len(results)))
                prompt = construct_prompt(context)
                jobs.append((
                    [{"role": "user", "content": prompt}],
                    model_path,
                    gen_type,
                    n,
                    max_tokens,
                    temperature,
                    api_key,
                    base_url,
                ))

            stop = False
            for responses, data_type in pool.imap_unordered(request_chat, jobs):
                for response in responses:
                    pair = parse_pair(response)
                    if not pair or pair["adversarial"] in seen:
                        continue
                    results.append({
                        "data_type": data_type,
                        "vanilla": pair["vanilla"],
                        "adversarial": pair["adversarial"],
                    })
                    seen.add(pair["adversarial"])
                    progress.update(1)
                    if len(results) >= num:
                        stop = True
                        break
                if stop:
                    break
            atomic_dump(results, save_path)
    progress.close()


if __name__ == "__main__":
    fire.Fire(main)
