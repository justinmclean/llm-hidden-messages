"""Measure hiding: hide each secret several times, reveal it with the right key and a wrong one,
and report how much cover text each needs.

    STEGO_KEY="correct horse battery" ~/dev/esp32-ai/.venv/bin/python tools/bench.py

Also reports how much of the model's probability the read-one-way filter in stego.py throws
away, since that is the price of making the cover readable back.
"""
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import stego  # noqa: E402

SECRETS = ["hi", "yes", "meet at 6", "back door", "The code is 4417",
           "bring the spare battery", "Not tonight, they are watching.",
           "Plan B: leave at dawn, take the north road."]
RUNS = 3


def filtered_mass(co, ids):
    """The share of the top-40's probability (at TEMP) that the filter drops at this step."""
    out = co.model(torch.tensor([[co.eot] + ids]))
    logits = (out[0] if isinstance(out, tuple) else out)[0, -1].double()
    logits[co.eot] = float("-inf")
    top = logits.topk(stego.TOP_K)
    p = (top.values / stego.TEMP).softmax(-1)
    kept = set(co.freqs(ids)[0])
    return sum(p[i].item() for i, t in enumerate(top.indices.tolist()) if t not in kept)


def main():
    co = stego.Coder(stego.key_from_env())
    wrong = stego.Coder(stego.hashlib.sha256(b"wrong horse").digest())
    rows, exact, wrong_ok, drops, bits, secs = [], 0, 0, [], [], []
    for s in SECRETS:
        for _ in range(RUNS):
            t0 = time.time()
            text, ids, fixed = co.hide(s.encode())
            secs.append(time.time() - t0)
            back = co.reveal(text)
            exact += back == s.encode()
            try:
                wrong_ok += wrong.reveal(text) == s.encode()
            except Exception:
                pass
            bits.append(8 * (stego.NONCE + 1 + len(s)) / fixed)
            drops += [filtered_mass(co, ids[:i]) for i in range(0, len(ids), 10)]
            rows.append((s, len(ids), len(text)))
    print(f"| Secret | Bytes | Tokens | Characters | Characters a secret byte |")
    print(f"|---|---|---|---|---|")
    for s in SECRETS:
        r = [x for x in rows if x[0] == s]
        tok = [x[1] for x in r]
        ch = [x[2] for x in r]
        print(f"| {s} | {len(s)} | {min(tok)}-{max(tok)} | {min(ch)}-{max(ch)} | "
              f"{statistics.mean(ch) / len(s):.0f} |")
    n = len(SECRETS) * RUNS
    print(f"\n{exact} of {n} came back exactly with the right key; {wrong_ok} of {n} with a wrong key.")
    print(f"Hidden bits a token, while the secret is being fixed: mean {statistics.mean(bits):.2f}, "
          f"range {min(bits):.2f}-{max(bits):.2f}")
    print(f"Probability the read-one-way filter drops, sampled every 10th step ({len(drops)} steps): "
          f"mean {100 * statistics.mean(drops):.1f}%, median {100 * statistics.median(drops):.1f}%, "
          f"max {100 * max(drops):.1f}%")
    print(f"Seconds to hide one secret on this Mac: mean {statistics.mean(secs):.2f}, max {max(secs):.2f}")


if __name__ == "__main__":
    main()
