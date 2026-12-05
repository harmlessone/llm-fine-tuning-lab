# Parameter-efficient LLM fine-tuning
LoRA causal-language-model adaptation of SmolLM2-135M using PyTorch, Transformers and PEFT. Answer-only loss masking, gradient clipping, adapter serialization and held-out evaluation.

The original six-example technical QA smoke experiment remains in train.py. The expanded experiment.py uses 210 unique synthetic addition questions (180 train / 30 held out), deterministic splitting, greedy generation exact match and teacher-forced loss comparison against the base model. It is a controlled experiment, not a benchmark of broad reasoning or real customer usefulness.

```sh
pip install -r requirements.txt
pytest -q
python experiment.py --epochs 2
```
CPU or CUDA supported. Requires downloading base model weights. The expanded experiment has not been executed in the authoring session. No adapter weights or performance claims until training runs. See GitHub Actions manual training workflow for reproducible artifact generation.
