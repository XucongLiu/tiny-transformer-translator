"""Cross-entropy (no smoothing) per token on the held-out test set, and the top-1 confidence. Run with MT_OUT/MT_ABL."""
import json, torch, torch.nn.functional as F
from mt import load, encode_all, pad, PAD, OUT
m, ten, tzh = load()
_, src, tgt = encode_all("pairs_test.tsv", ten, tzh)
tot, n, conf = 0.0, 0, 0.0
with torch.no_grad():
    for i in range(0, len(src), 256):
        s, t = pad(src[i:i+256]), pad(tgt[i:i+256])
        lg = m(s, t[:, :-1]).float(); y = t[:, 1:]
        mask = y != PAD
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=PAD, reduction="sum").item()
        conf += lg.softmax(-1).max(-1).values[mask].sum().item(); n += mask.sum().item()
r = dict(test_loss=round(tot / n, 3), avg_top1_confidence=round(conf / n, 3))
print(r); (OUT / "testloss.json").write_text(json.dumps(r))
