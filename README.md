# LLM Fine-Tuning Lab
Parameter-efficient adaptation of SmolLM2-135M for support ticket intent classification across six categories. The original arithmetic and technical QA experiments remain as smoke examples.

```mermaid
flowchart LR
 D[Synthetic ticket scenarios] --> S[Disjoint templates and products]
 S --> T[288 training examples]
 S --> E[36 held-out examples]
 B[Base model] --> L[LoRA adaptation]
 T --> L
 B --> E
 L --> E --> M[Accuracy, macro F1, loss and confusion matrix]
 L --> A[Adapter export and reload] --> I[Inference CLI]
```
## Run
```sh
pip install -r requirements.txt
pytest -q
python support_experiment.py --epochs 2
python infer.py "I cannot access my account"
```
Training uses answer-only causal loss, deterministic seed, gradient clipping and frozen base weights. Evaluation uses held-out templates and product names, strict generation label matching, invalid output rate, macro F1, per-class metrics, confusion matrix and before/after loss. The adapter is reloaded and checked against a held-out prediction. CI exports metrics, per-example predictions and weights. Results are not asserted until the experiment completes. Synthetic data is deliberately small and does not establish real customer performance, robust paraphrase handling or calibrated confidence. No live deployment claimed. CPU execution may be slow; CUDA is supported.
