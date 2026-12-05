import argparse
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
from train import BASE
from support_experiment import classify
def main():
    p=argparse.ArgumentParser();p.add_argument("text");p.add_argument("--adapter",default="support-adapter");a=p.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    tokenizer=AutoTokenizer.from_pretrained(a.adapter)
    model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE).to(device),a.adapter).eval()
    print(classify(model,tokenizer,a.text,device))
if __name__=="__main__":main()
