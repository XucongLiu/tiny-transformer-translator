"""A small English -> Chinese Transformer (the original encoder-decoder of "Attention Is All You Need"), written out
by hand so every piece can be shown in the video.

    python mt.py tok                 # train the two BPE tokenizers
    python mt.py train               # train the model (snapshots in ckpt/, probe translations in train_log.json)
    python mt.py eval                # BLEU on the held-out test set, greedy vs beam search
    python mt.py show "I eat dinner at home."   # translate + draw the attention maps
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"   # a CPU works too, slower
_CJK = ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei"]


def cjk_fonts():
    """The Chinese-capable fonts installed here (for the attention-map labels), then the default font."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in _CJK if f in have] + ["sans-serif"]
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL = ["<pad>", "<unk>", "<s>", "</s>"]
CFG = dict(d=256, heads=4, enc_layers=3, dec_layers=3, ff=1024, drop=0.1, max_len=64)
TRAIN = dict(steps=12000, batch=128, peak_lr=1e-3, warmup=1000, smooth=0.1, seed=0, pe=True, post_ln=False)
# experiments: MT_ABL='{"pe": false}' etc. overrides CFG / TRAIN; MT_OUT=runs/<name> keeps each run apart
import os  # noqa: E402
for _k, _v in json.loads(os.environ.get("MT_ABL", "{}")).items():
    (CFG if _k in CFG else TRAIN)[_k] = _v
OUT = HERE / os.environ.get("MT_OUT", ".")
SNAPS = [0, 100, 300, 600, 1000, 2000, 4000, 8000, 12000]
PROBES = ["I eat dinner at home.", "Where is the train station?", "She doesn't like coffee.",
          "I have two cats and a dog.", "Tomorrow we will go to Beijing by train."]


# ---------------------------------------------------------------- data and tokenizers
def pairs(name):
    return [l.split("\t") for l in (HERE / name).read_text(encoding="utf-8").splitlines()]


def zh_words(text):
    """Chinese has no spaces, so jieba first splits it into words; BPE then never merges across a word boundary."""
    import logging
    import jieba
    jieba.setLogLevel(logging.WARNING)
    return " ".join(w for w in jieba.lcut(text) if w.strip())


class ZhTok:
    """The Chinese BPE tokenizer behind a jieba word split; decoding just glues the pieces together."""

    def __init__(s, tok):
        s.tok = tok

    def encode(s, text):
        return s.tok.encode(zh_words(text))

    def decode(s, ids):
        return "".join(s.tok.id_to_token(i) for i in ids if i >= len(SPECIAL))

    def id_to_token(s, i):
        return s.tok.id_to_token(i)

    def get_vocab_size(s):
        return s.tok.get_vocab_size()


def make_tokenizers():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tr = pairs("pairs_train.tsv")
    for lang, col, size in [("en", 0, 6000), ("zh", 1, 6000)]:
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        if lang == "en":
            tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(),      # a space becomes "▁"
                                                       pre_tokenizers.Punctuation()])    # punctuation alone
            tok.decoder = decoders.Metaspace()
            texts = [p[0] for p in tr]
        else:
            tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()                        # the jieba words
            texts = [zh_words(p[1]) for p in tr]
        tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=size, special_tokens=SPECIAL, min_frequency=2))
        tok.save(str(HERE / f"tok_{lang}.json"))
        ex = tr[7][col]
        print(lang, tok.get_vocab_size(), "|", ex, "->", (tok.encode(ex if lang == "en" else zh_words(ex))).tokens)


def tokenizers_():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(HERE / "tok_en.json")), ZhTok(Tokenizer.from_file(str(HERE / "tok_zh.json")))


def encode_all(name, ten, tzh):
    P = pairs(name)
    src = [ten.encode(e).ids[:CFG["max_len"] - 1] + [EOS] for e, _ in P]
    tgt = [[BOS] + tzh.encode(c).ids[:CFG["max_len"] - 2] + [EOS] for _, c in P]
    return P, src, tgt


def pad(seqs):
    L = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], device=DEV)


# ---------------------------------------------------------------- the model
def sinusoid(n, d):
    pos = torch.arange(n).unsqueeze(1)
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class Attention(nn.Module):
    """Multi-head attention: softmax(Q K^T / sqrt(d_k)) V, with a mask (padding, and the future in the decoder)."""

    def __init__(s, d, heads, drop):
        super().__init__()
        s.h, s.dk = heads, d // heads
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
        s.drop = nn.Dropout(drop)
        s.keep, s.att = False, None

    def forward(s, x, mem, mask):
        B, Lq, D = x.shape
        q = s.q(x).view(B, Lq, s.h, s.dk).transpose(1, 2)
        k = s.k(mem).view(B, -1, s.h, s.dk).transpose(1, 2)
        v = s.v(mem).view(B, -1, s.h, s.dk).transpose(1, 2)
        score = q @ k.transpose(-1, -2) / math.sqrt(s.dk)
        a = score.masked_fill(~mask, float("-inf")).softmax(-1)
        if s.keep:
            s.att = a.detach().float().cpu()
        return s.o((s.drop(a) @ v).transpose(1, 2).reshape(B, Lq, D))


class EncoderLayer(nn.Module):
    def __init__(s, d, heads, ff, drop):
        super().__init__()
        s.att, s.ln1, s.ln2 = Attention(d, heads, drop), nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(drop), nn.Linear(ff, d))
        s.drop = nn.Dropout(drop)

    def forward(s, x, mask):
        if TRAIN["post_ln"]:                                     # the 2017 paper: add first, then normalise
            x = s.ln1(x + s.drop(s.att(x, x, mask)))
            return s.ln2(x + s.drop(s.ff(x)))
        h = s.ln1(x)
        x = x + s.drop(s.att(h, h, mask))                       # self-attention: each word looks at the sentence
        return x + s.drop(s.ff(s.ln2(x)))                       # feed-forward: each word on its own


class DecoderLayer(nn.Module):
    def __init__(s, d, heads, ff, drop):
        super().__init__()
        s.self_att, s.cross = Attention(d, heads, drop), Attention(d, heads, drop)
        s.ln1, s.ln2, s.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(drop), nn.Linear(ff, d))
        s.drop = nn.Dropout(drop)

    def forward(s, y, mem, self_mask, cross_mask):
        if TRAIN["post_ln"]:
            y = s.ln1(y + s.drop(s.self_att(y, y, self_mask)))
            y = s.ln2(y + s.drop(s.cross(y, mem, cross_mask)))
            return s.ln3(y + s.drop(s.ff(y)))
        h = s.ln1(y)
        y = y + s.drop(s.self_att(h, h, self_mask))             # masked: only the Chinese written so far
        y = y + s.drop(s.cross(s.ln2(y), mem, cross_mask))      # cross-attention: look at the English
        return y + s.drop(s.ff(s.ln3(y)))


class Transformer(nn.Module):
    def __init__(s, n_src, n_tgt, d, heads, enc_layers, dec_layers, ff, drop, max_len):
        super().__init__()
        s.d = d
        s.src_emb, s.tgt_emb = nn.Embedding(n_src, d, padding_idx=PAD), nn.Embedding(n_tgt, d, padding_idx=PAD)
        s.register_buffer("pe", sinusoid(max_len, d), persistent=False)
        s.enc = nn.ModuleList(EncoderLayer(d, heads, ff, drop) for _ in range(enc_layers))
        s.dec = nn.ModuleList(DecoderLayer(d, heads, ff, drop) for _ in range(dec_layers))
        s.ln_enc, s.ln_dec = nn.LayerNorm(d), nn.LayerNorm(d)
        s.out = nn.Linear(d, n_tgt, bias=False)
        s.out.weight = s.tgt_emb.weight                          # the output layer reuses the Chinese embeddings
        s.drop = nn.Dropout(drop)
        for e in (s.src_emb, s.tgt_emb):                         # small start: emb * sqrt(d) has size ~1
            nn.init.normal_(e.weight, std=d ** -0.5)
            with torch.no_grad():
                e.weight[PAD] = 0

    def embed(s, emb, ids):
        return s.drop(emb(ids) * math.sqrt(s.d) + (s.pe[:ids.shape[1]] if TRAIN["pe"] else 0))

    def encode(s, src):
        m = (src != PAD)[:, None, None, :]
        x = s.embed(s.src_emb, src)
        for layer in s.enc:
            x = layer(x, m)
        return (x if TRAIN["post_ln"] else s.ln_enc(x)), m

    def decode(s, tgt, mem, src_mask):
        L = tgt.shape[1]
        causal = torch.ones(L, L, dtype=torch.bool, device=tgt.device).tril()[None, None]
        self_mask = causal & (tgt != PAD)[:, None, None, :]
        y = s.embed(s.tgt_emb, tgt)
        for layer in s.dec:
            y = layer(y, mem, self_mask, src_mask)
        return s.out(y if TRAIN["post_ln"] else s.ln_dec(y))                                # a score for every Chinese token in the vocabulary

    def forward(s, src, tgt_in):
        mem, m = s.encode(src)
        return s.decode(tgt_in, mem, m)

    def keep_attention(s, on=True):
        for mod in s.modules():
            if isinstance(mod, Attention):
                mod.keep = on


def build(ten, tzh):
    return Transformer(ten.get_vocab_size(), tzh.get_vocab_size(), **CFG).to(DEV)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def greedy(m, src, max_new=40):
    mem, sm = m.encode(src)
    y = torch.full((src.shape[0], 1), BOS, device=DEV)
    done = torch.zeros(src.shape[0], dtype=torch.bool, device=DEV)
    for _ in range(max_new):
        nxt = m.decode(y, mem, sm)[:, -1].argmax(-1)
        nxt = nxt.masked_fill(done, PAD)
        y = torch.cat([y, nxt[:, None]], 1)
        done |= nxt == EOS
        if done.all():
            break
    return y


@torch.no_grad()
def beam(m, src, k=4, max_new=40, alpha=0.6):
    """Keep the k best partial translations; score = total log-probability / length^alpha."""
    mem, sm = m.encode(src)
    beams = [([BOS], 0.0)]
    finished = []
    for _ in range(max_new):
        y = pad([b[0] for b in beams])
        logp = m.decode(y, mem.expand(len(beams), -1, -1), sm.expand(len(beams), -1, -1, -1))[:, -1].log_softmax(-1)
        cand = []
        for (seq, sc), lp in zip(beams, logp):
            top = lp.topk(k)
            cand += [(seq + [t], sc + v) for v, t in zip(top.values.tolist(), top.indices.tolist())]
        cand.sort(key=lambda c: -c[1])
        beams = []
        for seq, sc in cand:
            (finished if seq[-1] == EOS else beams).append((seq, sc))
            if len(beams) == k:
                break
        if len(finished) >= k or not beams:
            break
    best = max(finished or beams, key=lambda c: c[1] / len(c[0]) ** alpha)
    return best[0]


def to_text(tzh, ids):
    ids = [i for i in ids if i not in (BOS, PAD)]
    return tzh.decode(ids[:ids.index(EOS)] if EOS in ids else ids)


def translate(m, ten, tzh, sents, how="greedy"):
    m.eval()
    out = []
    if how == "greedy":
        for i in range(0, len(sents), 256):
            src = pad([ten.encode(s).ids + [EOS] for s in sents[i:i + 256]])
            out += [to_text(tzh, r) for r in greedy(m, src).tolist()]
    else:
        for s in sents:
            out.append(to_text(tzh, beam(m, pad([ten.encode(s).ids + [EOS]]))))
    return out


# ---------------------------------------------------------------- training
def lr_at(step):
    """Linear warm-up, then decay as 1/sqrt(step) (the schedule of the original paper)."""
    w = TRAIN["warmup"]
    if w == 0:                                                   # no warm-up: start at the peak, same decay
        return TRAIN["peak_lr"] * min(1.0, math.sqrt(1000 / (step + 1)))
    return TRAIN["peak_lr"] * min((step + 1) / w, math.sqrt(w / (step + 1)))


def train():
    torch.manual_seed(TRAIN["seed"])
    ten, tzh = tokenizers_()
    _, src, tgt = encode_all("pairs_train.tsv", ten, tzh)
    m = build(ten, tzh)
    print(f"{sum(p.numel() for p in m.parameters()):,} parameters, {len(src)} training pairs", flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=TRAIN["peak_lr"], betas=(0.9, 0.98), eps=1e-9)
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    log = dict(cfg=CFG, train=TRAIN, loss=[], probes={})
    order = sorted(range(len(src)), key=lambda i: len(src[i]))    # similar lengths together: less padding
    chunks = [order[i:i + TRAIN["batch"]] for i in range(0, len(order), TRAIN["batch"])]
    g = torch.Generator().manual_seed(TRAIN["seed"])
    t0, run = time.time(), []
    step = 0
    while step <= TRAIN["steps"]:
        for ci in torch.randperm(len(chunks), generator=g).tolist():
            if step in SNAPS or step == TRAIN["steps"]:          # the final model is always saved
                torch.save(m.state_dict(), OUT / "ckpt" / f"step{step:05d}.pt")
            if step % 250 == 0 or step in SNAPS:
                log["probes"][step] = translate(m, ten, tzh, PROBES)
                m.train()
            if step > TRAIN["steps"]:
                break
            idx = chunks[ci]
            s = pad([src[i] for i in idx])
            t = pad([tgt[i] for i in idx])
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                logits = m(s, t[:, :-1])                          # teacher forcing: feed the true Chinese so far
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t[:, 1:].reshape(-1),
                                   ignore_index=PAD, label_smoothing=TRAIN["smooth"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            run.append(loss.item())
            if step % 100 == 0:
                log["loss"].append((step, sum(run) / len(run)))
                run = []
            if step % 1000 == 0:
                print(f"step {step:6d}  loss {log['loss'][-1][1]:.3f}  lr {lr_at(step):.2e}  "
                      f"{time.time() - t0:5.0f}s  | {log['probes'][max(k for k in log['probes'] if k <= step)][0]}",
                      flush=True)
            step += 1
    (OUT / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def load(step=None):
    ten, tzh = tokenizers_()
    m = build(ten, tzh)
    f = OUT / "ckpt" / (f"step{step:05d}.pt" if step is not None else f"step{TRAIN['steps']:05d}.pt")
    m.load_state_dict(torch.load(f, map_location=DEV, weights_only=True))
    return m.eval(), ten, tzh


def evaluate():
    import sacrebleu
    m, ten, tzh = load()
    P = pairs("pairs_test.tsv")
    refs = {}
    for e, c in P:
        refs.setdefault(e, []).append(c)
    ens = list(refs)
    nref = max(map(len, refs.values()))
    ref_streams = [[refs[e][i] if i < len(refs[e]) else refs[e][0] for e in ens] for i in range(nref)]
    res = {}
    for how in ["greedy", "beam"]:
        t0 = time.time()
        hyp = translate(m, ten, tzh, ens, how)
        bleu = sacrebleu.corpus_bleu(hyp, ref_streams, tokenize="zh")
        res[how] = dict(bleu=round(bleu.score, 1), seconds=round(time.time() - t0, 1), sample=list(zip(ens, hyp))[:40])
        print(f"{how:7s} BLEU {bleu.score:.1f}  ({len(ens)} unseen sentences, {time.time() - t0:.0f}s)")
    (OUT / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for (e, g), (_, b) in list(zip(res["greedy"]["sample"], res["beam"]["sample"]))[:25]:
        print(f"  {e}\n     greedy: {g}\n     beam  : {b}\n     human : {refs[e][0]}")


def show(sentence, step=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = cjk_fonts()
    m, ten, tzh = load(step)
    src_ids = ten.encode(sentence).ids + [EOS]
    out = beam(m, pad([src_ids]))
    zh = to_text(tzh, out)
    m.keep_attention(True)
    with torch.no_grad():
        m(pad([src_ids]), pad([out[:-1]]))
    m.keep_attention(False)
    src_tok = [ten.id_to_token(i).replace("▁", "") or "▁" for i in src_ids[:-1]] + ["</s>"]
    out_tok = [tzh.id_to_token(i).replace("▁", "") or "▁" for i in out[1:]]
    print(f"{sentence}  ->  {zh}")
    print("  English tokens:", src_tok)
    print("  Chinese tokens:", out_tok)
    # cross-attention of the last decoder layer, averaged over heads: which English token each Chinese token reads
    cross = m.dec[-1].cross.att[0].mean(0)
    enc_self = m.enc[0].att.att[0]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.8), facecolor="#0E1220",
                            gridspec_kw=dict(width_ratios=[1.15, 1]))
    for ax, a, xs, ys, title in [(axs[0], cross, src_tok, out_tok, "cross-attention (decoder → encoder)"),
                                 (axs[1], enc_self.mean(0), src_tok, src_tok, "encoder self-attention, layer 1")]:
        ax.imshow(a, cmap="magma", vmin=0, vmax=float(a.max()))
        ax.set_xticks(range(len(xs)), xs, color="w", rotation=45, ha="right", fontsize=11)
        ax.set_yticks(range(len(ys)), ys, color="w", fontsize=12)
        ax.set_title(title, color="w")
    fig.suptitle(f"{sentence}  →  {zh}", color="w", fontsize=14)
    fig.tight_layout()
    f = OUT / "maps" / (f"att_{''.join(c for c in sentence if c.isalnum())[:30]}"
                         f"{'' if step is None else f'_s{step}'}.png")
    f.parent.mkdir(exist_ok=True)
    fig.savefig(f, dpi=110, facecolor=fig.get_facecolor())
    print("  saved", f)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tok":
        make_tokenizers()
    elif cmd == "train":
        train()
    elif cmd == "eval":
        evaluate()
    elif cmd == "show":
        step = int(sys.argv[3]) if len(sys.argv) > 3 else None
        show(sys.argv[2], step)
