import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model

BASE = "HuggingFaceTB/SmolLM2-135M"
TRAIN = [
    ("What is a webhook?", "An HTTP callback triggered by an event."),
    ("What is a retry?", "Repeating a failed operation under a bounded policy."),
    ("What is idempotency?", "Repeating an operation without additional effects."),
    ("What is a rate limit?", "A bound on requests within a time window."),
    ("What is a dead letter queue?", "A destination for messages that could not be processed."),
    ("What is authentication?", "Verifying the identity of a caller."),
]
EVAL = [
    ("Why use idempotency keys?", "To prevent duplicate side effects."),
    ("Why use a timeout?", "To bound waiting for an operation."),
]

def encode(tokenizer, question, answer, device):
    prefix = tokenizer("Question: "+question+"\nAnswer:", add_special_tokens=False)["input_ids"]
    suffix = tokenizer(" "+answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = torch.tensor([prefix+suffix], device=device)
    labels = torch.tensor([[-100]*len(prefix)+suffix], device=device)
    return {"input_ids":ids, "attention_mask":torch.ones_like(ids), "labels":labels}

@torch.no_grad()
def evaluate(model, tokenizer, device):
    model.eval()
    losses = [model(**encode(tokenizer,q,a,device)).loss.item() for q,a in EVAL]
    return sum(losses)/len(losses)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("adapter"))
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE).to(device)
    baseline = evaluate(base,tokenizer,device)
    model = get_peft_model(base,LoraConfig(r=8,lora_alpha=16,
        target_modules=["q_proj","v_proj"],lora_dropout=.05,task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    for _ in range(args.epochs):
        model.train()
        for q,a in TRAIN:
            optimizer.zero_grad()
            loss = model(**encode(tokenizer,q,a,device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
    result = {"base_eval_loss":baseline,"adapter_eval_loss":evaluate(model,tokenizer,device),
              "train_examples":len(TRAIN),"eval_examples":len(EVAL)}
    args.output.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__ == "__main__":
    main()
