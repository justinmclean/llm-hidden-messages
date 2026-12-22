# Hidden messages

Hides a short secret message inside a children's story, and gets it back out. A small language model writes the story, and the secret steers which words it picks. Anyone with the same model and the same passphrase can get the secret back. Everyone else just sees a story.

It runs on a Mac.

## An example

The secret "meet at 6" came out as this story:

> Once upon a time, there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she saw a big tree and decided to crawl over it. She crawled over to the tree and found a smooth rock. She tried to take it back, but it was too heavy for her to carry.
> Lily started to cry because she really wanted to keep the rock, but she couldn't. She felt sad because she loved the rock so much. Suddenly, her mom walked up and picked her up.

Hide "meet at 6" again and you get a different story.

## How it works

A language model writes one piece at a time, where a piece is a word or part of a word. At each point it gives a list of likely next pieces, each with a chance, such as "girl" 40%, "boy" 30%, "dog" 10% and so on. Normally one is chosen at random, going by those chances. Here the secret chooses instead.

First the secret is made into a number. A computer stores text as bytes, and each byte is a number from 0 to 255. Put the secret's bytes (after scrambling, see below) one after another behind a "0." and you get one long number between 0 and 1. It's like turning the bytes 104 and 105 into 0.104105, except in base 256 instead of base 10.

The range from 0 to 1 is then shared out between the pieces on the list, so "girl" gets 0 to 0.4, "boy" 0.4 to 0.7, and so on. Whichever piece's share holds the number is written. That share is then shared out again for the next piece, and so on, each step narrowing in on the number. Once the range is narrow enough to pin the number down, the story finishes its sentence and stops.

More likely pieces get bigger shares, so they're written more often, and the story reads like the model's own writing.

To get the secret back, the same model reads the story. At each point it makes the same list with the same chances, so it shares out the range exactly as the writer did. When the story was written, "girl" was only chosen because the number was in its share, 0 to 0.4. So when the reader sees "girl", it knows the number is somewhere between 0 and 0.4. The next piece is only in the story because the number was in its share of that, which narrows it further. By the end of the story the range is narrow enough to give the number exactly, and splitting the number back into bytes gives the secret.

This is how my [language model zip program](https://github.com/justinmclean/esp32-llm-zip) compresses text, done the other way round. The zip program turns a story into a number; this turns a number into a story. Ziegler, Deng and Rush described hiding messages this way, with a language model and the same coding method, in [Neural Linguistic Steganography](https://arxiv.org/abs/1909.01496) (2019).

This only works if, when reading the story back, the model gives exactly the same likely pieces, with exactly the same chances, as it did when writing it.

That may sound wrong, since chatbots give different answers to the same question. But the randomness is in the picking, not the model. Given the same text, the model works out the same chances every time; a chatbot then picks a piece at random, going by those chances. Here the secret does that picking, so there's no randomness left. Hiding and reading back in separate runs on the Mac's main processor gave the secret back exactly every time.

Even a tiny difference in the maths breaks it, though. I hid 21 secrets with the model running on a Mac's main processor, then read them back with it running on the same Mac's graphics chip. Its numbers differed by at most 0.00002, and all 21 secrets came back wrong. So read a story back on the same setup that wrote it. I've only tested one Mac, not two different computers.

Two more things were needed:

- **The secret is scrambled with a passphrase first.** Without it, anyone with the same model could read the secret. Scrambling also mixes in some random data, which is why the same secret gives a different story each time. With the wrong passphrase you get gibberish back, not an error.
- **The same text must not come from two different sets of picks.** The model doesn't write whole words. It writes from a fixed set of 4,096 pieces: common words like "inside" are one piece, and others are built from several. Its set has "inside", but also "in" and "side". So "inside" in a story could be one pick or two, and the reader, who only sees the text, can't tell which shares to follow. To stop this, when two pieces on the list could make the same text, like "in" and "inside", only the more likely one is offered.

The model is the small TinyStories model from [esp32-ai](https://github.com/justinmclean/esp32-ai). It has 8.9 million weights and was trained on TinyStories, a set of simple children's stories. At each point only its 40 most likely pieces go on the list. Pieces further down are very unlikely, and letting them in tends to make the story read badly; keeping only the top few is a common way to keep a model's writing sensible. I chose 40 and didn't try other numbers.

## How long the stories are

Each secret hidden 3 times:

| Secret | Story length, in characters |
|---|---|
| hi | 176 to 283 |
| yes | 222 to 394 |
| meet at 6 | 344 to 590 |
| back door | 371 to 542 |
| The code is 4417 | 472 to 703 |
| bring the spare battery | 643 to 948 |
| Not tonight, they are watching. | 1,038 to 1,209 |
| Plan B: leave at dawn, take the north road. | 1,144 to 1,326 |

All 24 came back exactly with the right passphrase, and none with a wrong one. Each took under a second to hide.

A story is about 30 to 100 times as long as its secret. Short secrets come out relatively longer, because 5 extra bytes, the random data and the secret's length, are hidden along with every secret.

The model can only write about 500 pieces in one go, so secrets can't be very long. I estimate the limit at 45 to 70 characters, but haven't measured it.

## Running it

It uses the model code and trained model from [esp32-ai](https://github.com/justinmclean/esp32-ai), which you need at `~/dev/esp32-ai` (or set `ESP32AI` to where it is). The trained model isn't in either repository, so make it first, from the esp32-ai folder:

```bash
uv run python -m research.tinystories.prepare --vocab 4096
uv run python -m research.cardmoe.train --arm dense --tag lp1 --steps 3000 --vocab 4096 --seed 0
```

That saves `runs/cardmoe-dense-lp1-s0.pt`, the file this program loads.

Then, from this folder, set the passphrase and hide a secret, saving the story to a file:

```bash
export STEGO_KEY="a passphrase both sides know"
~/dev/esp32-ai/.venv/bin/python tools/stego.py hide "meet at 6" > story.txt
```

To get the secret back, with the same passphrase set:

```bash
~/dev/esp32-ai/.venv/bin/python tools/stego.py reveal "$(cat story.txt)"
```

The story has to be exactly as it was written, line breaks included. When I changed "little" to "litle", reading back stopped with an error.

Two more commands:

- `tools/stego.py test "meet at 6" "back door"` hides each secret, gets it back, and says whether it matched.
- `tools/bench.py` makes the table above.
- `tools/cross_device.py` hides on the Mac's main processor and reads back on its graphics chip.

## Limits

- Someone with the same model can spot the longer stories. Left to write on its own, the model now and then uses an unlikely piece: one outside its top 40, or one of the pieces left off the list to avoid the "in" and "inside" problem. These stories never do. I had the model write 24 stories of 300 pieces on its own, at the same setting hiding uses, and every one had at least one such piece, 5.5 on average. For each hidden story I also worked out the chance that the model writing on its own would have produced none: 38% for "hi", between 1% and 8% for the middle-length secrets, and 0.015% for "Plan B: leave at dawn, take the north road." So with the model in hand, a long story with no unlikely pieces is a strong sign of a hidden message. Without the model, there's nothing to check against. `tools/missing_pieces.py` makes these numbers.

## Licence

MIT ([LICENSE](LICENSE)). The model code comes from esp32-ai, also MIT, and isn't copied here.
