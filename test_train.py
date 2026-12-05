from train import TRAIN, EVAL, encode

def test_heldout_questions():
    assert not ({q for q,_ in TRAIN} & {q for q,_ in EVAL})

def test_prompt_mask():
    class Tokenizer:
        eos_token_id = 0
        def __call__(self, text, **kwargs):
            return {"input_ids":[1]*len(text.split())}
    batch = encode(Tokenizer(),"question","answer","cpu")
    assert batch["labels"][0,0].item() == -100
    assert batch["labels"][0,-1].item() == 0
    assert batch["input_ids"].shape == batch["labels"].shape
