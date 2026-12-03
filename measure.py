"""Measurements for the video outline's "(to measure)" items, all on the trained baseline model (ckpt/).

    python measure.py top5      # next-word probabilities after 明天我们要…, and at temperatures 0.5 / 1 / 2
    python measure.py emb       # nearest neighbours in the Chinese embedding table (do clusters really form?)
    python measure.py kv        # greedy decoding with and without a KV cache: same output? how much faster?
    python measure.py snaps     # the aligning head (layer 2, head 3) at every training snapshot -> maps/head_snaps.png
"""
import json
import math
import sys
import time

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

import torch.nn.functional as F

from mt import BOS, EOS, HERE, PAD, TRAIN, greedy, load, pad, pairs, to_text

SENT = "Tomorrow we will go to Beijing by train."
OUT = HERE / "measure.json"


def save(key, val):
    d = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    d[key] = val
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


@torch.no_grad()
def top5():
    m, ten, tzh = load()
    src = pad([ten.encode(SENT).ids + [EOS]])
    res = {}
    for prefix in ["", "明天", "明天我们", "明天我们要", "明天我们要乘火车"]:
        ids = [BOS] + (tzh.encode(prefix).ids if prefix else [])
        logits = m(src, pad([ids]))[0, -1]
        row = {}
        for T in [0.5, 1.0, 2.0]:
            p = (logits / T).softmax(-1)
            top = p.topk(5)
            row[f"T={T}"] = [(tzh.id_to_token(i), round(v, 4)) for v, i in zip(top.values.tolist(),
                                                                              top.indices.tolist())]
        res[prefix or "<s>"] = row
        print(f"after '{prefix}':")
        for k, v in row.items():
            print(f"   {k:6s}", "  ".join(f"{w} {q:.1%}" for w, q in v))
    save("top5", res)


@torch.no_grad()
def emb():
    m, ten, tzh = load()
    E = F.normalize(m.tgt_emb.weight.float(), dim=1)
    groups = {"numbers": "一 两 三 四 五 六 七 八 九 十".split(),
              "family": "爸爸 妈妈 哥哥 姐姐 弟弟 妹妹 儿子 女儿 父亲 母亲".split(),
              "animals": "猫 狗 鸟 马 鱼 牛 猪 老虎 狮子 兔子".split(),
              "places": "北京 上海 东京 纽约 伦敦 巴黎 中国 日本 美国 英国".split(),
              "colours": "红色 蓝色 绿色 黄色 白色 黑色".split(),
              "time": "今天 明天 昨天 早上 晚上 星期一 现在".split()}
    vocab = tzh.tok.get_vocab()
    # rare tokens barely move from their random start, so compare only with tokens seen >= 20 times
    from collections import Counter
    cnt = Counter(i for _, c in pairs("pairs_train.tsv") for i in tzh.encode(c).ids)
    common = torch.tensor([cnt[i] >= 20 for i in range(E.shape[0])], device=E.device)
    print(f"{int(common.sum())} tokens seen >= 20 times")
    res, hit, tot = {}, 0, 0
    for g, words in groups.items():
        words = [w for w in words if w in vocab]
        for w in words:
            sims = E @ E[vocab[w]]
            sims[vocab[w]] = -1
            sims[~common] = -1
            nn = [tzh.id_to_token(i) for i in sims.topk(5).indices.tolist()]
            same = sum(x in words for x in nn)
            hit, tot = hit + same, tot + 5
            res[w] = nn
            print(f"{g:8s} {w:4s} -> {' '.join(nn)}   ({same}/5 same group)")
    print(f"overall: {hit}/{tot} = {hit / tot:.0%} of the 5 nearest neighbours are in the same group")
    save("emb_neighbours", dict(neighbours=res, same_group=f"{hit}/{tot}"))


# ------------------------------------------------------------------ KV cache
def heads_(mod, x):
    B, L, _ = x.shape
    return x.view(B, L, mod.h, mod.dk).transpose(1, 2)


def attend(mod, q, k, v, mask=None):
    s = q @ k.transpose(-1, -2) / math.sqrt(mod.dk)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    o = s.softmax(-1) @ v
    B, _, L, _ = o.shape
    return mod.o(o.transpose(1, 2).reshape(B, L, -1))


@torch.no_grad()
def greedy_cached(m, src, max_new=40):
    """Same as mt.greedy, but each step feeds only the newest token; past keys/values are kept in a cache."""
    mem, sm = m.encode(src)
    B = src.shape[0]
    cross = [(heads_(l.cross, l.cross.k(mem)), heads_(l.cross, l.cross.v(mem))) for l in m.dec]
    cache = [[None, None] for _ in m.dec]
    tok = torch.full((B, 1), BOS, device=src.device)
    out, done = [tok], torch.zeros(B, dtype=torch.bool, device=src.device)
    for t in range(max_new):
        y = m.tgt_emb(tok) * math.sqrt(m.d) + (m.pe[t:t + 1] if TRAIN["pe"] else 0)
        for li, l in enumerate(m.dec):
            h = l.ln1(y)
            k, v = heads_(l.self_att, l.self_att.k(h)), heads_(l.self_att, l.self_att.v(h))
            if cache[li][0] is not None:
                k, v = torch.cat([cache[li][0], k], 2), torch.cat([cache[li][1], v], 2)
            cache[li] = [k, v]
            y = y + attend(l.self_att, heads_(l.self_att, l.self_att.q(h)), k, v)
            y = y + attend(l.cross, heads_(l.cross, l.cross.q(l.ln2(y))), *cross[li], sm)
            y = y + l.ff(l.ln3(y))
        nxt = m.out(m.ln_dec(y))[:, -1].argmax(-1).masked_fill(done, PAD)
        out.append(nxt[:, None])
        done |= nxt == EOS
        tok = nxt[:, None]
        if done.all():
            break
    return torch.cat(out, 1)


def kv():
    m, ten, tzh = load()
    ens = sorted({e for e, _ in pairs("pairs_test.tsv")})
    res = {}
    for bs in [1, 256]:
        for name, fn in [("no cache", greedy), ("KV cache", greedy_cached)]:
            sync()
            t0, outs = time.time(), []
            for i in range(0, len(ens), bs):
                src = pad([ten.encode(s).ids + [EOS] for s in ens[i:i + bs]])
                outs += [to_text(tzh, r) for r in fn(m, src).tolist()]
            sync()
            res[(bs, name)] = (time.time() - t0, outs)
            print(f"batch {bs:3d}  {name:8s}  {time.time() - t0:6.2f} s for {len(ens)} sentences", flush=True)
        same = sum(a == b for a, b in zip(res[(bs, 'no cache')][1], res[(bs, 'KV cache')][1]))
        print(f"   identical translations: {same}/{len(ens)};  speed-up x{res[(bs, 'no cache')][0] / res[(bs, 'KV cache')][0]:.2f}")
    # long outputs are where the cache matters: time 1 sentence generating 60 tokens without stopping
    save("kv", {f"batch{bs} {n}": round(v[0], 2) for (bs, n), v in res.items()})


@torch.no_grad()
def snaps():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mt import cjk_fonts
    plt.rcParams["font.family"] = cjk_fonts()
    from mt import SNAPS, beam
    m, ten, tzh = load()
    src_ids = ten.encode(SENT).ids + [EOS]
    final = beam(m, pad([src_ids]))                                  # rows: the final model's translation
    xs = [ten.id_to_token(i).replace("▁", "") for i in src_ids[:-1]]
    ys = [tzh.id_to_token(i) for i in final[1:-1]]
    steps = [s for s in SNAPS if s > 0]
    fig, axs = plt.subplots(2, (len(steps) + 1) // 2, figsize=(4.2 * ((len(steps) + 1) // 2), 8.4),
                            facecolor="#0E1220")
    for ax, st in zip(axs.flat, steps):
        mm, _, _ = load(st)
        mm.keep_attention(True)
        mm(pad([src_ids]), pad([final[:-1]]))
        a = mm.dec[1].cross.att[0, 2][:-1, :-1]
        own = to_text(tzh, beam(mm, pad([src_ids])))
        ax.imshow(a, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(xs)), xs, color="w", rotation=60, fontsize=8)
        ax.set_yticks(range(len(ys)), ys, color="w", fontsize=9)
        ax.set_title(f"step {st}\n{own}", color="w", fontsize=10)
    for ax in list(axs.flat)[len(steps):]:
        ax.axis("off")
    fig.suptitle("layer 2 head 3 during training (rows: the final translation)", color="#F4D35E")
    fig.tight_layout()
    f = HERE / "maps" / "head_snaps.png"
    fig.savefig(f, dpi=90, facecolor="#0E1220")
    print(f)


if __name__ == "__main__":
    dict(top5=top5, emb=emb, kv=kv, snaps=snaps)[sys.argv[1]]()
