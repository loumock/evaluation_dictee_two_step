"""Fine-tuning de TrOCR (LoRA ou complet) sur les paires ligne/texte.

Usage :
    uv run python -m evaluation_dictee.finetune.trocr.train \
        --base trocr-large-fr --mode lora --lr 2e-5 --epochs 5 \
        --data <paires train> --val <paires val>

Les réglages sont des **points de départ** issus de scripts communautaires, à
valider sur le corpus (voir ``finetune/README.md``). L'arrêt anticipé est sur
le CER de validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ... import metrics, registry
from ..pairs import load_pairs
from .dataset import make_collate, make_dataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default="trocr-large-fr", help="nom de registre du TrOCR de base")
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument(
        "--lr", type=float, default=2e-5, help="taux d'apprentissage (complet : 1e-5 à 3e-5)"
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument(
        "--patience", type=int, default=3, help="arrêt anticipé (epochs sans amélioration)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-dir", default="~/htr_kraken_outputs/trocr")
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="charger en 4-bit (bitsandbytes) si le GPU manque",
    )
    p.add_argument("--data", required=True, help="dossier paires train (save_pairs)")
    p.add_argument("--val", required=True, help="dossier paires val (save_pairs)")
    return p


def setup_special_tokens(model, processor):
    """Fixe les jetons spéciaux du décodeur (points de départ communautaires).

    - ``decoder_start_token_id`` = jeton ``cls`` du tokenizer ;
    - ``pad_token_id`` = jeton padding ;
    - ``eos_token_id`` = séparateur du tokenizer ;
    - taille du vocabulaire ajustée à celle du décodeur.
    """
    tok = processor.text_tokenizer
    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.bos_token_id = tok.cls_token_id
    model.config.eos_token_id = tok.sep_token_id
    model.resize_token_embeddings(len(tok))
    return model


def compute_val_cer(eval_pred, processor) -> dict:
    """CER de validation : logits → texte, labels (``-100`` → pad) → texte."""
    logits, label_ids = eval_pred
    pred_ids = logits.argmax(-1)
    pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)
    lab = label_ids.copy()
    lab[lab == -100] = processor.text_tokenizer.pad_token_id
    lab_text = processor.batch_decode(lab, skip_special_tokens=True)
    n = max(len(lab_text), 1)
    cer = sum(metrics.error_rate(a, b) for a, b in zip(lab_text, pred_text, strict=True)) / n
    return {"val_cer": cer}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    import torch
    from transformers import (
        Trainer,
        TrainingArguments,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
    )

    spec = registry.get_model(args.base)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_kwargs = {}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    processor = TrOCRProcessor.from_pretrained(spec.hf_id)
    model = VisionEncoderDecoderModel.from_pretrained(spec.hf_id, **model_kwargs)
    setup_special_tokens(model, processor)

    train_ds = make_dataset(load_pairs(args.data))
    val_ds = make_dataset(load_pairs(args.val))
    collate = make_collate(processor, args.max_length)

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        if args.load_in_4bit:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()

    def compute_metrics(eval_pred):
        return compute_val_cer(eval_pred, processor)

    save_dir = Path(args.save_dir).expanduser() / f"{spec.name}_{args.mode}_seed{args.seed}"
    targs = TrainingArguments(
        output_dir=str(save_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="val_cer",
        greater_is_better=False,
        early_stopping_patience=args.patience,
        seed=args.seed,
        gradient_checkpointing=True,
        fp16=(device == "cuda"),
        logging_steps=50,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
        compute_metrics=compute_metrics,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(save_dir)
    processor.save_pretrained(save_dir)
    print(f"[trocr] sauvegardé dans {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
