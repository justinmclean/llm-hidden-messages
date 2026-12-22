"""Hide a short secret in a children's story written by a small language model, and get it
back. On the Mac, with esp32-ai's dense TinyStories model.

    python tools/stego.py hide   "secret"           prints the cover story
    python tools/stego.py reveal "cover story"      prints the secret
    python tools/stego.py test   "secret" ...       hides and reveals each, and reports

The secret is encrypted with a key from the passphrase in STEGO_KEY, which both sides share:

    STEGO_KEY="correct horse" python tools/stego.py hide "meet at 6"

Run with esp32-ai's Python, which has torch and tokenizers:

    ~/dev/esp32-ai/.venv/bin/python tools/stego.py test "meet at 6"

How: it's arithmetic coding run backwards. The secret, with a length byte in front, is a binary
fraction x. Each step the model's probabilities for the next token split the current interval
(starting at [0, 1)) into one piece per token, and the token whose piece holds the middle of
x's range is written out. Once the interval is inside x's range, every bit of the secret is
fixed; the text then carries on to the end of a sentence. Revealing runs the same model on the
same tokens and reads the bits back off the interval. The interval is exact (Fraction), so
there's no rounding in the coding; the model's probabilities only have to come out the same on
both sides, which they do on the same machine.

Encryption, with Python's own hashlib and hmac: the key is scrypt of the passphrase, and the
keystream is HMAC-SHA256 in counter mode (NIST SP 800-108's counter-mode construction) over a
fresh random 4-byte nonce and a block counter. What's hidden is the nonce, then the length byte
and the secret XORed with the keystream, so every hidden bit looks random: covers don't share
openings, the same secret gives different text each time, and without the key the bits are
noise. There's no authentication tag (it would cost 16 more bytes), so a wrong key gives
garbage, not an error.

Each step keeps the TOP_K most likely tokens at temperature TEMP, as whole-number frequencies
summing to 2^16, so both sides split the interval identically. Of those, a token is dropped if
its text starts another more likely candidate's text, or another's text starts it. What's left
can only be read one way, so revealing matches the text piece by piece instead of running the
tokeniser, which can split the same text into different tokens.
"""
import hashlib
import hmac
import os
import sys
from fractions import Fraction

import torch

AI = os.path.expanduser(os.environ.get("ESP32AI", "~/dev/esp32-ai"))
sys.path.insert(0, AI)
from research.cardmoe.model import Config, MoeLM  # noqa: E402
from research.tinystories.train import variant_dir  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MODEL = os.path.join(AI, "runs", "cardmoe-dense-lp1-s0.pt")
TOP_K = 40
TEMP = float(os.environ.get("TEMP", 0.7))
TOTAL = 1 << 16
MAX_TOKENS, MAX_TAIL = 511, 40              # 511 plus the start token fills the model's 512 window
ENDS = (".", "!", "?")
NONCE = 4


def key_from_env():
    phrase = os.environ.get("STEGO_KEY")
    if not phrase:
        sys.exit("set STEGO_KEY to the shared passphrase")
    return hashlib.scrypt(phrase.encode(), salt=b"esp32-hidden-messages", n=1 << 14, r=8, p=1, dklen=32)


def keystream(key, nonce, n):
    out = b""
    for i in range((n + 31) // 32):
        out += hmac.new(key, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
    return out[:n]


def xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b))

torch.set_grad_enabled(False)


class Coder:
    def __init__(self, key):
        self.key = key
        ck = torch.load(MODEL, map_location="cpu", weights_only=False)
        self.model = MoeLM(Config(**ck["cfg"]))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.tok = Tokenizer.from_file(str(variant_dir(4096) / "tokenizer.json"))
        self.eot = self.tok.token_to_id("<|endoftext|>")

    def freqs(self, ids):
        """The next token's candidates and their whole-number frequencies, summing to TOTAL."""
        out = self.model(torch.tensor([[self.eot] + ids]))
        logits = (out[0] if isinstance(out, tuple) else out)[0, -1].double()
        logits[self.eot] = float("-inf")
        top = logits.topk(TOP_K)
        keep, texts = [], []
        for i, t in enumerate(top.indices.tolist()):              # most likely first
            s = self.piece(t)
            if s and not any(s.startswith(k) or k.startswith(s) for k in texts):
                keep.append(i)
                texts.append(s)
        p = (top.values[keep] / TEMP).softmax(-1)
        f = (p * (TOTAL - len(keep))).floor().long() + 1           # every candidate at least 1
        f[0] += TOTAL - int(f.sum())
        return [top.indices[i].item() for i in keep], f.tolist()

    def piece(self, t):
        return self.tok.decode([t])

    def hide(self, secret):
        if len(secret) > 255:
            raise ValueError("a secret can be at most 255 bytes")
        nonce = os.urandom(NONCE)
        plain = bytes([len(secret)]) + secret
        data = nonce + xor(plain, keystream(self.key, nonce, len(plain)))
        n = 8 * len(data)
        lo_s = Fraction(int.from_bytes(data, "big"), 1 << n)
        mid = lo_s + Fraction(1, 1 << (n + 1))
        lo, w, ids, fixed = Fraction(0), Fraction(1), [], None
        while len(ids) < MAX_TOKENS:
            cand, f = self.freqs(ids)
            c = 0
            for t, fi in zip(cand, f):
                if lo + w * Fraction(c + fi, TOTAL) > mid:
                    lo, w = lo + w * Fraction(c, TOTAL), w * Fraction(fi, TOTAL)
                    ids.append(t)
                    break
                c += fi
            if fixed is None and lo >= lo_s and lo + w <= lo_s + Fraction(1, 1 << n):
                fixed = len(ids)
            if fixed is not None and (len(ids) - fixed >= MAX_TAIL or self.tok.decode([ids[-1]]).rstrip().endswith(ENDS)):
                break
        if fixed is None:
            raise RuntimeError("the secret needs more than the model's 512-token window; try a shorter one")
        return "".join(self.piece(t) for t in ids), ids, fixed

    def reveal(self, text):
        ids, pos = [], 0
        lo, w = Fraction(0), Fraction(1)
        while pos < len(text):
            cand, f = self.freqs(ids)
            j = next((j for j, t in enumerate(cand) if text.startswith(self.piece(t), pos)), None)
            if j is None:
                raise ValueError(f"no candidate matches the text at {text[pos:pos + 20]!r}")
            lo, w = lo + w * Fraction(sum(f[:j]), TOTAL), w * Fraction(f[j], TOTAL)
            ids.append(cand[j])
            pos += len(self.piece(cand[j]))
        head = int(lo * (1 << (8 * (NONCE + 1)))).to_bytes(NONCE + 1, "big")
        nonce = head[:NONCE]
        size = head[NONCE] ^ keystream(self.key, nonce, 1)[0]      # the length byte
        total = NONCE + 1 + size
        data = int(lo * (1 << (8 * total))).to_bytes(total, "big")
        return xor(data[NONCE:], keystream(self.key, nonce, 1 + size))[1:]


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    co = Coder(key_from_env())
    if cmd == "hide":
        print(co.hide(args[0].encode())[0])
    elif cmd == "reveal":
        print(co.reveal(args[0]).decode(errors="replace"))
    elif cmd == "test":
        for s in args:
            text, ids, fixed = co.hide(s.encode())
            try:
                back = co.reveal(text)
            except ValueError as e:
                back = str(e).encode()
            ok = "exact" if back == s.encode() else "WRONG"
            print(f"{s!r}: {len(s)} bytes -> {len(ids)} tokens ({fixed} to fix the secret), {len(text)} characters; "
                  f"{ok}")
            print(f"    {text!r}")


if __name__ == "__main__":
    main()
