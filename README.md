# Hidden messages

Hides a short secret in a children's story written by a small language model, and reads it back exactly. It's a language model compressor run backwards: the secret picks which of the model's likely next tokens gets written, so the story reads like the model's own writing. This runs on the Mac.

"meet at 6", with a shared passphrase, came out as:

> Once upon a time, there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she saw a big tree and decided to crawl over it. She crawled over to the tree and found a smooth rock. She tried to take it back, but it was too heavy for her to carry.
> Lily started to cry because she really wanted to keep the rock, but she couldn't. She felt sad because she loved the rock so much. Suddenly, her mom walked up and picked her up.

## How it works

- **The model** is the dense TinyStories model from [esp32-ai](https://github.com/justinmclean/esp32-ai)'s `research/cardmoe`: 8 layers, 256 wide, a 4,096-token vocabulary, 8.9M weights, in PyTorch.
- **Hiding** is arithmetic coding in reverse. The secret is a binary fraction. At each step the model's 40 most likely tokens, at temperature 0.7, split the current range into slices, and the token whose slice holds the secret is written. Once every bit is fixed, the story ends at the next full stop, question mark or exclamation mark.
- **Revealing** runs the same model over the story, rebuilds the slices, and reads the fraction back. The range is an exact `Fraction`, so the coding has no rounding.
- **Read one way:** a tokeniser can split the same text into different tokens, which breaks revealing. So any candidate whose text starts another more likely candidate's text, or is the start of one, is dropped, and revealing matches the story piece by piece instead of tokenising it.
- **Encryption:** the secret is encrypted first, with a key from a shared passphrase (scrypt) and an HMAC-SHA256 counter-mode keystream, both from Python's standard library. Four random bytes go in front, so the same secret gives a different story each time. There's no check value, so a wrong passphrase gives random bytes, not an error.

## Results

`tools/bench.py` hides 8 secrets 3 times each:

| Secret | Bytes | Tokens | Characters | Characters a secret byte |
|---|---|---|---|---|
| hi | 2 | 44-68 | 176-283 | 106 |
| yes | 3 | 53-93 | 222-394 | 93 |
| meet at 6 | 9 | 87-144 | 344-590 | 49 |
| back door | 9 | 95-135 | 371-542 | 49 |
| The code is 4417 | 16 | 112-164 | 472-703 | 35 |
| bring the spare battery | 23 | 166-245 | 643-948 | 33 |
| Not tonight, they are watching. | 31 | 269-302 | 1038-1209 | 36 |
| Plan B: leave at dawn, take the north road. | 43 | 284-321 | 1144-1326 | 28 |

- All 24 came back exactly with the right passphrase, and none with a wrong one.
- Each token carries 1.2 hidden bits on average (0.72 to 1.60).
- The read-one-way filter drops 1.2% of the model's probability on average (median 0.1%, at most 43.9% at one step).
- Hiding takes under a second on a Mac.

The model reads at most 512 tokens, which caps how long a secret can be. From the rates above that's roughly 45 to 70 bytes; the exact limit hasn't been measured.

## Running it

It needs a checkout of [esp32-ai](https://github.com/justinmclean/esp32-ai) at `~/dev/esp32-ai` (or set `ESP32AI`), with its Python environment, its 4,096-token TinyStories tokeniser, and the trained checkpoint `runs/cardmoe-dense-lp1-s0.pt`. The checkpoint isn't in either repository. It was trained with `research/cardmoe/train.py --arm dense --steps 3000 --vocab 4096 --seed 0`, the settings it records.

```bash
export STEGO_KEY="a passphrase both sides know"
~/dev/esp32-ai/.venv/bin/python tools/stego.py hide "meet at 6"
~/dev/esp32-ai/.venv/bin/python tools/stego.py reveal "Once upon a time, ..."
~/dev/esp32-ai/.venv/bin/python tools/stego.py test "meet at 6" "back door"
~/dev/esp32-ai/.venv/bin/python tools/bench.py
```

Both sides need exactly the same probabilities, so a story only reveals reliably on the same kind of machine that hid it.

## Limits

- It never writes a token outside the model's top 40, and the filter shifts the probabilities slightly, so someone with the same model could tell the stories apart from the model's ordinary writing.
- The stories read as machine-written children's stories, which may look out of place where a message is expected.
- The idea isn't new: see Ziegler, Deng and Rush, [Neural Linguistic Steganography](https://arxiv.org/abs/1909.01496) (2019).

## Licence

MIT ([LICENSE](LICENSE)). The model code it imports at run time is from [esp32-ai](https://github.com/justinmclean/esp32-ai), also MIT, and isn't copied here.
