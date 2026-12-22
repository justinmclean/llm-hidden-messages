"""How easy is it to tell a hidden-message story from the model's ordinary writing?

Hiding only ever writes pieces that are on its list: the model's 40 most likely, minus any
dropped so that the text can only be read one way. Ordinary writing picks from all 4,096 pieces
by their chances, so now and then it writes a piece that hiding never would. This measures:

1. Ordinary writing: the model writes stories on its own, at temperature 1.0 (its own chances)
   and at 0.7 (the temperature hiding uses), and we count pieces hiding could never have written.
2. Hidden stories: for each, the chance that ordinary writing of the same text would have
   stayed on the list at every step. A small chance means a hidden story stands out.

    STEGO_KEY="correct horse battery" ~/dev/esp32-ai/.venv/bin/python tools/missing_pieces.py
"""
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import stego  # noqa: E402

STORIES, LENGTH = 24, 300
SECRETS = ["hi", "meet at 6", "The code is 4417", "bring the spare battery",
           "Not tonight, they are watching.", "Plan B: leave at dawn, take the north road."]


def logits(co, ids):
    out = co.model(torch.tensor([[co.eot] + ids]))
    x = (out[0] if isinstance(out, tuple) else out)[0, -1].double()
    x[co.eot] = float("-inf")
    return x


def main():
    co = stego.Coder(stego.key_from_env())
    torch.manual_seed(0)

    print("Ordinary writing,", STORIES, "stories of", LENGTH, "pieces each:")
    for temp in (1.0, 0.7):
        per_story = []
        for _ in range(STORIES):
            ids, off = [], 0
            for _ in range(LENGTH):
                p = (logits(co, ids) / temp).softmax(-1)
                t = torch.multinomial(p.float(), 1).item()
                off += t not in co.freqs(ids)[0]
                ids.append(t)
            per_story.append(off)
        none = sum(1 for n in per_story if n == 0)
        print(f"  temperature {temp}: pieces hiding couldn't have written, per story: "
              f"mean {statistics.mean(per_story):.1f}, range {min(per_story)}-{max(per_story)}; "
              f"stories with none: {none} of {STORIES}")

    print("Hidden stories: chance ordinary writing would stay on the list for the whole story")
    for temp in (1.0, 0.7):
        chances = []
        for s in SECRETS:
            text, ids, _ = co.hide(s.encode())
            logp = 0.0
            for i in range(len(ids)):
                p = (logits(co, ids[:i]) / temp).softmax(-1)
                on = sum(p[t].item() for t in co.freqs(ids[:i])[0])
                logp += math.log(on)
            chances.append(math.exp(logp))
        print(f"  temperature {temp}: " + ", ".join(f"{c:.2g}" for c in chances))


if __name__ == "__main__":
    main()
