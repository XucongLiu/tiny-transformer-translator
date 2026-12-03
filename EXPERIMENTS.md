# Measured results (source of truth for the script)

**Model:** encoder–decoder, 3 + 3 layers, d = 256, 4 heads, FF 1024, pre-LN, dropout 0.1, 8,602,624 parameters
(shared Chinese/output embeddings).

**Data:** Tatoeba, 41,920 training pairs and 1,054 test pairs, covering 1,000 English sentences never seen in
training. That is 399 k English and 397 k Chinese tokens.

**Training:**
- 12,000 steps, batch 128;
- Adam (0.9, 0.98), peak learning rate 1e-3, warm-up 1,000 steps, then 1/√step;
- label smoothing 0.1, gradient clip 1.0;
- 386 s on the RTX 3070 (later runs: ~290 s).

**Baseline:**
- BLEU: greedy 38.9, beam 39.3 (beam 4, α 0.6). Second seed: greedy 38.9, beam 39.6.
- Test loss (cross-entropy, no smoothing): 2.452. Average top-1 confidence: 72%.
- Training loss: 11.0 (step 0) → 3.9 (step 1,000) → 2.1 (step 4,000) → 1.62 (step 12,000).
- Label-smoothing loss floor: 1.19.

## Experiments (one change each; files in runs/)

| Run | Beam BLEU | Greedy | Test loss | Top-1 confidence | Note |
|---|---|---|---|---|---|
| baseline (ckpt/) | 39.3 | 38.9 | 2.452 | 0.720 | |
| base_seed1 | 39.6 | 38.9 | 2.432 | 0.725 | noise ≈ ±0.3 BLEU |
| no_pe | 38.1 | 37.3 | 2.523 | 0.706 | Word order lost (order_test.json): Mary loves Tom → 汤姆爱玛丽; Mary is taller than Tom → 汤姆比玛丽高; The table is on the cat → 猫在桌子上 |
| no_smooth | 38.1 | 37.9 | 3.018 | 0.832 | Training loss 0.245: overconfident |
| no_warmup (pre-LN) | 39.4 | 38.2 | 2.430 | 0.713 | No effect with pre-LN |
| heads1 | 38.4 | 37.7 | 2.431 | 0.708 | Small effect |
| postln (2017 design) | 39.3 | 39.3 | 2.417 | 0.729 | |
| postln_nowarm | **1.5** | 1.5 | 3.713 | 0.483 | Collapsed; the Beijing probe → 汤姆是个好厨师。 |
| run_v1 (Chinese BPE without jieba) | 36.9 | 35.8 | – | – | Odd tokens: 我在, 只猫 |
| ckpt_bad (embedding init ×16) | – | – | – | – | Loss 244 at start; 我我我我。 at steps 4–5 k |

## Measurements (measure.py, kv_long.py; measure.json)

**Top-3 after 明天我们要** (English: "Tomorrow we will go to Beijing by train."):

| Temperature | 去 | 乘 | 坐 |
|---|---|---|---|
| 1 | 44.3% | 28.4% | 20.0% |
| 0.5 | 61.9% | 25.4% | 12.6% |
| 2 | 5.3% | 4.3% | 3.6% |

Decoding that sentence: greedy gives 明天我们要去北京火车的。, beam gives 明天我们要乘火车去北京。

**Embedding neighbours** (only among the 1,947 tokens seen ≥ 20 times): 29% of the 5 nearest neighbours fall in the
same hand-made group (75 / 255); by chance it would be ≈ 0.5%. Examples:
- 红色 → 黑色, 白色, 蓝色;
- 哥哥 → 弟弟, 兄弟, 姐姐;
- 今天 → 今晚, 明天, 昨晚.

Animals don't cluster.

**KV cache:** gives identical translations on all 1,000 test sentences.

| Setting | Speed-up |
|---|---|
| 1,000 test sentences, batch 1 | ×1.2 |
| 1,000 test sentences, batch 256 | ×2.1 |
| Forced length 10 tokens (batch 64) | ×1.2 |
| Forced length 100 tokens | ×2.2 |
| Forced length 200 tokens | ×5.3 |
| Forced length 300 tokens | ×6.5 |
| Forced length 400 tokens | ×9.0 |

**Snapshots** of the Beijing sentence (beam; maps/head_snaps.png):

| Step | Translation |
|---|---|
| 300 | 她她她。 |
| 1,000 | 明天我们去去火车。 |
| 2,000 | 明天我们去北京乘火车。 |
| 4,000 | 明天我们会乘火车去北京。 |
| 12,000 | 明天我们要乘火车去北京。 |

Layer 2, head 3 goes from uniform at step 100 to a clean alignment by step 4,000.

**Examples** (eval.json, beam):

| English | Model | Human |
|---|---|---|
| Arabic must be read from right to left. | 阿拉伯语必须从右往左读。 | 阿拉伯语要从右往左读。 |
| Are we afraid of death? | 我们怕死吗？ | 我们怕死吗？ (identical) |
| A fallen tree blocked the path. | 一棵倒下的树挡住了路。 | 一棵倒下的树挡住了通道。 |
| A camel is to the desert what a ship is to the sea. | 海龟到了海沙漠。 | 駱駝是沙漠之舟。 |
| Anne accepted Henry's proposal. | 安接受了安娜的建议。 | 安妮接受了亨利的求婚。 |
| I have two cats and a dog. | 我有两只猫。 | (the 。 row attends to "and") |

The character 舟 is not in the vocabulary.
