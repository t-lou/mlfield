# gpt: language-model learning projects

Small from-scratch language models in plain PyTorch, written to understand self-attention.

| File | Content |
| --- | --- |
| `bert.py` | BERT encoder without `nn.MultiheadAttention` / `nn.TransformerEncoder`, trained with masked language modeling |

```bash
python -m experiments.gpt.bert --smoke                    # quick check with synthetic data
python -m experiments.gpt.bert --text corpus.txt --pack   # own text, one paragraph per line
python -m experiments.gpt.bert --smoke --plot attn.png    # also save attention heatmaps
```

The only shared import is `components.utils.device`. Comments and docstrings are in German.
