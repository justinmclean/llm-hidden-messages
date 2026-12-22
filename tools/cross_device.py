"""Hide secrets with the model on the CPU and read them back with it on the GPU (Apple's MPS),
to see whether tiny differences in the arithmetic break reading back.

    ~/dev/esp32-ai/.venv/bin/python tools/cross_device.py
"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
import stego
key = stego.hashlib.sha256(b"x").digest()
cpu = stego.Coder(key)
gpu = stego.Coder(key)
gpu.model.to("mps")
orig = gpu.model.forward
def fwd(idx, *a, **k):
    out = orig(idx.to("mps"), *a, **k)
    return tuple(o.cpu() if torch.is_tensor(o) else o for o in out) if isinstance(out, tuple) else out.cpu()
gpu.model.forward = fwd
secrets = ["hi", "meet at 6", "back door", "The code is 4417", "bring the spare battery",
           "Not tonight, they are watching.", "Plan B: leave at dawn, take the north road."]
ok = bad = err = 0
for s in secrets * 3:
    text = cpu.hide(s.encode())[0]
    try:
        back = gpu.reveal(text)
        if back == s.encode(): ok += 1
        else: bad += 1
    except Exception as e:
        err += 1
print(f"hidden on CPU, read on GPU: {ok} exact, {bad} wrong, {err} errors of {3*len(secrets)}")
# how close are the two? largest logit difference on one story
text, ids, _ = cpu.hide(b"meet at 6")
x = torch.tensor([[cpu.eot] + ids])
a = cpu.model(x); a = a[0] if isinstance(a, tuple) else a
b = gpu.model(x); b = b[0] if isinstance(b, tuple) else b
print("largest score difference CPU vs GPU:", (a - b).abs().max().item())
