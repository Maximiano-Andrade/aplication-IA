import argparse
import json
import os
from pathlib import Path


def _load_training_dependencies():
    try:
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as error:
        raise RuntimeError(
            "Dependências ausentes. Instale o PyTorch com CUDA e "
            "requirements-training.txt."
        ) from error
    return (
        torch,
        LoraConfig,
        PeftModel,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main():
    args = _parse_args()
    (
        torch,
        LoraConfig,
        PeftModel,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    ) = _load_training_dependencies()

    if not torch.cuda.is_available():
        raise RuntimeError("O treinamento exige uma GPU NVIDIA com CUDA disponível.")
    if not args.dataset.is_file():
        raise RuntimeError("O arquivo com exemplos de treinamento não existe.")

    with args.dataset.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    examples = dataset.get("examples")
    if not isinstance(examples, list) or not examples:
        raise RuntimeError("O conjunto de exemplos está vazio.")

    token = os.getenv("HF_TOKEN")
    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        token=token,
        quantization_config=quantization,
        torch_dtype=compute_dtype,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type=TaskType.CAUSAL_LM,
        ),
    )

    encoded_examples = []
    for example in examples:
        messages = []
        if dataset.get("system_prompt"):
            messages.append(
                {"role": "system", "content": dataset["system_prompt"]}
            )
        messages.append({"role": "user", "content": example["question"]})
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        complete_ids = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": example["answer"]}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if complete_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(
                "O formato de conversa deste modelo não permite preparar os exemplos."
            )

        completion_ids = complete_ids[len(prompt_ids) :]
        prompt_ids = prompt_ids[-1024:]
        completion_ids = completion_ids[: 2048 - len(prompt_ids)]
        if not completion_ids:
            raise RuntimeError("Um exemplo não contém tokens de resposta treináveis.")
        input_ids = prompt_ids + completion_ids
        encoded_examples.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(
                    [-100] * len(prompt_ids) + completion_ids, dtype=torch.long
                ),
            }
        )

    def collate(features):
        sequence_length = max(len(feature["input_ids"]) for feature in features)
        input_ids = torch.full(
            (len(features), sequence_length),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )
        labels = torch.full((len(features), sequence_length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(features), sequence_length), dtype=torch.long)
        for index, feature in enumerate(features):
            length = len(feature["input_ids"])
            input_ids[index, :length] = feature["input_ids"]
            labels[index, :length] = feature["labels"]
            attention_mask[index, :length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_directory = args.output_dir / "adapter"
    arguments = TrainingArguments(
        output_dir=str(adapter_directory),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        fp16=compute_dtype == torch.float16,
        bf16=compute_dtype == torch.bfloat16,
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=encoded_examples,
        data_collator=collate,
    )
    trainer.train()
    model.save_pretrained(adapter_directory, safe_serialization=True)
    tokenizer.save_pretrained(adapter_directory)
    del trainer, model
    torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        token=token,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    fine_tuned_model = PeftModel.from_pretrained(base_model, adapter_directory)
    merged_model = fine_tuned_model.merge_and_unload(safe_merge=True)
    merged_directory = args.output_dir / "merged"
    merged_model.save_pretrained(
        merged_directory, safe_serialization=True, max_shard_size="2GB"
    )
    tokenizer.save_pretrained(merged_directory)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
