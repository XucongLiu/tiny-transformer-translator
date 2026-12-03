"""Draw every cross-attention head (layers x heads) for one sentence: python heads.py "sentence" [step]"""
import sys, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mt import load, beam, pad, EOS, HERE
from mt import cjk_fonts
plt.rcParams["font.family"] = cjk_fonts()
s = sys.argv[1]
m, ten, tzh = load(int(sys.argv[2]) if len(sys.argv) > 2 else None)
src = ten.encode(s).ids + [EOS]; out = beam(m, pad([src]))
m.keep_attention(True)
with torch.no_grad(): m(pad([src]), pad([out[:-1]]))
xs = [ten.id_to_token(i).replace("▁", "") for i in src[:-1]] + ["</s>"]
ys = [tzh.id_to_token(i) for i in out[1:]]
L, H = len(m.dec), m.dec[0].cross.h
fig, axs = plt.subplots(L, H, figsize=(3.3 * H, 2.9 * L), facecolor="#0E1220")
for l in range(L):
    for h in range(H):
        ax = axs[l, h]; ax.imshow(m.dec[l].cross.att[0, h], cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(xs)), xs, color="w", rotation=60, fontsize=7)
        ax.set_yticks(range(len(ys)), ys, color="w", fontsize=8); ax.set_title(f"layer {l+1} head {h+1}", color="w", fontsize=9)
fig.tight_layout(); f = HERE / "maps" / "heads.png"; fig.savefig(f, dpi=90, facecolor="#0E1220"); print(f)
