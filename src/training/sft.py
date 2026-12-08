import os
os.environ["WANDB_DISABLED"]="true"
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
)
from trl import SFTTrainer, SFTConfig
import inspect
from multiprocessing import cpu_count
import fire

def main(dataset_file='../distill/out/8B/sft.json',
         base_model_name=None,
         output_dir='../../checkpoints/wild-sft',
         learning_rate=5e-4, batch_size=1, gradient_accumulation_steps=16):
    base_model_name = base_model_name or os.getenv('BASE_MODEL', 'Qwen/Qwen3-8B')

    dataset = load_dataset("json", data_files={'train': dataset_file})
    dataset = dataset['train'].shuffle(seed=42)

    device_map = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map=device_map,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def apply_chat_template(example, tokenizer):
        messages = []
        instruction = example['instruction']
        output = example['output']
        messages.append({"role": "user", "content": instruction})
        messages.append({"role": "assistant", "content": output})

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True)
        out = output.lstrip()
        if prompt.rstrip().endswith('<think>') and out.startswith('<think>'):
            out = out[len('<think>'):].lstrip('\n')
        example["text"] = prompt + out + tokenizer.eos_token

        return example

    dataset = dataset.map(apply_chat_template,
                                    num_proc=cpu_count(),
                                    fn_kwargs={"tokenizer": tokenizer},
                                    desc="Applying chat template",)


    lora_dropout=0.05
    lora_alpha=16
    lora_r=16
    def create_peft_config(model):
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            lora_dropout=lora_dropout,
            lora_alpha=lora_alpha,
            r=lora_r,
            bias="none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
        )

        model = get_peft_model(model, peft_config)

        model.print_trainable_parameters()

        return model, peft_config

    model, lora_config = create_peft_config(base_model)

    # TRL versions differ in sequence length and tokenizer parameter names.
    sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
    cfg_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        warmup_ratio=0.1,
        logging_steps=1,
        num_train_epochs=1,
        save_steps=10000,
        lr_scheduler_type="cosine",
        optim="adamw_torch",          # 原 paged_adamw_32bit 需 bitsandbytes;此机 bnb 加载失败,改 torch 版
        report_to="none",
    )
    if 'dataset_text_field' in sft_cfg_params:
        cfg_kwargs['dataset_text_field'] = 'text'
    if 'max_seq_length' in sft_cfg_params:
        cfg_kwargs['max_seq_length'] = 4096
    elif 'max_length' in sft_cfg_params:
        cfg_kwargs['max_length'] = 4096
    training_args = SFTConfig(**cfg_kwargs)

    try:
        trainer = SFTTrainer(
            model=base_model, args=training_args, train_dataset=dataset,
            peft_config=lora_config, processing_class=tokenizer,
        )
    except TypeError:
        trainer = SFTTrainer(
            model=base_model, args=training_args, train_dataset=dataset,
            peft_config=lora_config, tokenizer=tokenizer,
        )

    trainer.train()
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)

fire.Fire(main)
