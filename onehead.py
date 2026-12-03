"""One cross-attention head, big, for several sentences: python onehead.py LAYER HEAD "s1" "s2" ..."""
import sys, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mt import load, beam, pad, to_text, EOS, HERE
from mt import cjk_fonts
plt.rcParams["font.family"] = cjk_fonts()
l, h, sents = int(sys.argv[1]) - 1, int(sys.argv[2]) - 1, sys.argv[3:]
m, ten, tzh = load()
fig, axs = plt.subplots(1, len(sents), figsize=(6.6 * len(sents), 6), facecolor="#0E1220", squeeze=False)
for ax, s in zip(axs[0], sents):
    src = ten.encode(s).ids + [EOS]; out = beam(m, pad([src]))
    m.keep_attention(True)
    with torch.no_grad(): m(pad([src]), pad([out[:-1]]))
    m.keep_attention(False)
    a = m.dec[l].cross.att[0, h][:-1, :-1]                       # drop the </s> row and column
    xs = [ten.id_to_token(i).replace("▁", "") for i in src[:-1]]
    ys = [tzh.id_to_token(i) for i in out[1:-1]]
    ax.imshow(a, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(xs)), xs, color="w", rotation=40, ha="right", fontsize=13)
    ax.set_yticks(range(len(ys)), ys, color="w", fontsize=15)
    ax.set_title(f"{s}\n{to_text(tzh, out)}", color="w", fontsize=14)
fig.suptitle(f"cross-attention, layer {l+1} head {h+1}: which English word each Chinese word reads", color="#F4D35E", fontsize=14)
fig.tight_layout(); f = HERE / "maps" / f"head_L{l+1}H{h+1}.png"; fig.savefig(f, dpi=100, facecolor="#0E1220"); print(f)
