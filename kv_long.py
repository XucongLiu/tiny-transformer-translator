"""KV cache vs no cache for long outputs: generate exactly N tokens (no early stop), batch 64; timing only."""
import time, torch
sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
import mt
from mt import load, pad, EOS, BOS, sinusoid
import measure
m, ten, tzh = load()
m.pe = sinusoid(600, m.d).to(m.pe.device)          # positions beyond training length: fine for a timing test
src = pad([ten.encode("Tomorrow we will go to Beijing by train.").ids + [EOS]] * 64)
orig_greedy_eos = mt.EOS
mt.EOS = measure.EOS = -1
with torch.no_grad(): mt.greedy(m, src, max_new=20); measure.greedy_cached(m, src, max_new=20)   # warm-up
for n in [10, 50, 100, 200, 300, 400]:
    mt.EOS = measure.EOS = -1                       # never stop early
    times = []
    for fn in (mt.greedy, measure.greedy_cached):
        best = 1e9
        for _ in range(3):
            sync(); t0 = time.time()
            with torch.no_grad(): fn(m, src, max_new=n)
            sync(); best = min(best, time.time() - t0)
        times.append(best)
    print(f"{n:4d} tokens: no cache {times[0]:6.2f} s   KV cache {times[1]:6.2f} s   speed-up x{times[0]/times[1]:.1f}", flush=True)
