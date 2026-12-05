"""Compare base and adapted model on held-out support scenarios."""
import argparse,json,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import LoraConfig,get_peft_model,PeftModel
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
from support_dataset import dataset,LABELS
from train import BASE,encode

def prompt(text):
    return "Classify the support request as one of billing, access, shipping, technical, cancel, privacy. Return only the label. Request: "+text

@torch.no_grad()
def classify(model,tok,text,device):
    batch=tok("Question: "+prompt(text)+"\nAnswer:",return_tensors="pt",add_special_tokens=False).to(device)
    out=model.generate(**batch,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
    raw=tok.decode(out[0,batch["input_ids"].shape[1]:],skip_special_tokens=True).strip().lower()
    return raw if raw in LABELS else "invalid"

@torch.no_grad()
def evaluate(model,tok,rows,device):
    model.eval()
    truth=[a for _,a in rows]
    pred=[classify(model,tok,q,device) for q,_ in rows]
    losses=[model(**encode(tok,prompt(q),a,device)).loss.item() for q,a in rows]
    return {"accuracy":accuracy_score(truth,pred),"macro_f1":f1_score(truth,pred,labels=list(LABELS),average="macro",zero_division=0),"invalid_rate":pred.count("invalid")/len(pred),"mean_example_loss":sum(losses)/len(losses),"labels":list(LABELS)+["invalid"],"confusion_matrix":confusion_matrix(truth,pred,labels=list(LABELS)+["invalid"]).tolist(),"per_class":classification_report(truth,pred,labels=list(LABELS),output_dict=True,zero_division=0),"predictions":[{"text":q,"expected":a,"predicted":p} for (q,a),p in zip(rows,pred)]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--epochs",type=int,default=2);p.add_argument("--output",type=Path,default=Path("support-adapter"));a=p.parse_args()
    if a.epochs<1: p.error("epochs must be positive")
    set_seed(42);device="cuda" if torch.cuda.is_available() else "cpu"
    train,test=dataset();tok=AutoTokenizer.from_pretrained(BASE)
    base=AutoModelForCausalLM.from_pretrained(BASE).to(device)
    before=evaluate(base,tok,test,device)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],lora_dropout=.05,task_type="CAUSAL_LM"))
    params=sum(x.numel() for x in model.parameters() if x.requires_grad)
    total=sum(x.numel() for x in model.parameters())
    opt=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=2e-4)
    history=[];start=time.monotonic()
    for epoch in range(a.epochs):
        model.train();losses=[]
        for q,label in train:
            opt.zero_grad();loss=model(**encode(tok,prompt(q),label,device)).loss
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(loss.item())
        history.append({"epoch":epoch+1,"mean_example_loss":sum(losses)/len(losses)})
    after=evaluate(model,tok,test,device)
    a.output.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(a.output);tok.save_pretrained(a.output)
    fresh=AutoModelForCausalLM.from_pretrained(BASE).to(device)
    reloaded=PeftModel.from_pretrained(fresh,a.output).eval()
    probe=classify(reloaded,tok,test[0][0],device)
    assert probe==after["predictions"][0]["predicted"],"Adapter reload mismatch"
    report={"base_model":BASE,"seed":42,"device":device,"train_examples":len(train),"test_examples":len(test),"trainable_parameters":params,"total_parameters":total,"seconds":time.monotonic()-start,"history":history,"base":before,"adapted":after,"adapter_reload_check":True}
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("base","adapted")},indent=2))
if __name__=="__main__":main()
