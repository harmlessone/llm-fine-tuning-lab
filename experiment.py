"""Larger reproducible LoRA experiment using original synthetic arithmetic QA."""
import json
import random
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model
from train import BASE, encode

def dataset(seed=42):
    pairs=[(a,b) for a in range(1,21) for b in range(1,21) if a<=b]
    random.Random(seed).shuffle(pairs)
    def examples(items):
        return [(f"What is {a} plus {b}?",str(a+b)) for a,b in items]
    return examples(pairs[:180]),examples(pairs[180:])

@torch.no_grad()
def score(model,tok,rows,device):
    model.eval()
    loss=0
    correct=0
    for q,a in rows:
        loss+=model(**encode(tok,q,a,device)).loss.item()
        prompt=tok("Question: "+q+"\nAnswer:",return_tensors="pt",add_special_tokens=False).to(device)
        generated=model.generate(**prompt,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
        answer=tok.decode(generated[0,prompt["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        correct+=int(answer.splitlines()[0].strip()==a) if answer else 0
    return {"mean_loss":loss/len(rows),"exact_match":correct/len(rows),"examples":len(rows)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--output",type=Path,default=Path("adapter"))
    args=p.parse_args()
    if args.epochs<1:
        p.error("epochs must be positive")
    set_seed(42)
    device="cuda" if torch.cuda.is_available() else "cpu"
    train,heldout=dataset()
    tok=AutoTokenizer.from_pretrained(BASE)
    base=AutoModelForCausalLM.from_pretrained(BASE).to(device)
    before=score(base,tok,heldout,device)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],lora_dropout=.05,task_type="CAUSAL_LM"))
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    for _ in range(args.epochs):
        model.train()
        for q,a in train:
            opt.zero_grad()
            model(**encode(tok,q,a,device)).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    report={"base":before,"adapted":score(model,tok,heldout,device),"seed":42,"train_examples":len(train),"epochs":args.epochs}
    args.output.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
