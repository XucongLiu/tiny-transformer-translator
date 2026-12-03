# tiny-transformer-translator

A small English → Chinese **Transformer**, written out by hand in about 400 lines of PyTorch. It is the model from
the video *How a Transformer Works: we build one that translates English into Chinese*.

It is the original encoder–decoder design from *Attention Is All You Need* (Vaswani et al., 2017), just smaller:

| | Original paper (base) | This model |
|---|---|---|
| Layers | 6 encoder + 6 decoder | 3 + 3 |
| Model width / heads | 512 / 8 | 256 / 4 |
| Parameters | 65 M | 8.6 M |
| Training | 12 h on 8 GPUs | ~6 min on one RTX 3070 |

It scores **BLEU 39** on 1,000 English sentences it never saw in training.

一个手写的小型英译中 Transformer，是视频《Transformer 是怎么工作的：亲手造一个英译中模型》里用到的模型。
只有 860 万个参数，在一块游戏显卡上约 6 分钟就能训练完成。

## Quick start: translate with the trained model

```bash
pip install -r requirements.txt
python mt.py show "Tomorrow we will go to Beijing by train."
```

```
Tomorrow we will go to Beijing by train.  ->  明天我们要乘火车去北京。
  saved maps/att_....png     (cross-attention and encoder self-attention maps)
```

The trained weights (`ckpt/step12000.pt`, 34 MB) and both tokenizers (`tok_en.json`, `tok_zh.json`) are included, so
this works straight away. A GPU is used if there is one; a CPU works too, just more slowly.

## Train it yourself

```bash
python download_data.py      # Tatoeba sentences (~27 MB) -> pairs_train.tsv / pairs_test.tsv
python mt.py tok             # optional: retrain the two BPE tokenizers
python mt.py train           # ~6 min on a gaming GPU; snapshots in ckpt/, probe translations in train_log.json
python mt.py eval            # BLEU on the held-out sentences, greedy vs beam search
```

`python mt.py train` overwrites the included checkpoint. To keep it, write your run to its own folder (see below).

## The challenge from the video: change one thing

Each experiment changes one setting with `MT_ABL` and writes to its own folder with `MT_OUT`.

Bash:

```bash
MT_OUT=runs/no_pe MT_ABL='{"pe": false}' python mt.py train
MT_OUT=runs/no_pe MT_ABL='{"pe": false}' python mt.py eval
```

PowerShell:

```powershell
$env:MT_OUT="runs/no_pe"; $env:MT_ABL='{"pe": false}'; python mt.py train; python mt.py eval
```

Settings you can change:

| Setting | What it changes |
|---|---|
| `{"pe": false}` | No positional encoding |
| `{"heads": 1}` | 1 attention head instead of 4 |
| `{"smooth": 0.0}` | No label smoothing |
| `{"warmup": 0}` | No warm-up |
| `{"post_ln": true}` | The 2017 layer order (normalise after each sub-layer) |
| `{"d": 512, "enc_layers": 6, "dec_layers": 6}` | A bigger model |

Our results are in [EXPERIMENTS.md](EXPERIMENTS.md). Two highlights:
- Without positional encoding, "Mary loves Tom" is translated as 汤姆爱玛丽 (Tom loves Mary).
- The 2017 layer order without warm-up collapses to BLEU 1.5.

## Files

| File | What it does |
|---|---|
| `mt.py` | Everything: tokenizers, model, training, greedy and beam search, attention maps |
| `prep.py` | Builds English–Chinese pairs from the Tatoeba exports (simplified Chinese only) |
| `download_data.py` | Downloads the Tatoeba exports and runs `prep.py` |
| `heads.py`, `onehead.py` | Draw all cross-attention heads, or one head for several sentences |
| `measure.py` | Measures for the video: top-5 next words and temperature, embedding neighbours, KV cache, attention during training |
| `kv_long.py` | KV-cache timing for long outputs |
| `order_test.py`, `testloss.py` | Word-order test and held-out loss for any run |

## Credits

- **Data:** [Tatoeba](https://tatoeba.org), CC-BY 2.0 FR. The sentences are by the Tatoeba contributors.
- **Chinese word splitting:** [jieba](https://github.com/fxsjy/jieba).
- **Tokenizers:** [Hugging Face tokenizers](https://github.com/huggingface/tokenizers).
- **BLEU:** [sacrebleu](https://github.com/mjpost/sacrebleu).
- **Architecture:** Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.

The code is MIT licensed (see [LICENSE](LICENSE)).
