"""Train a byte-level BPE (default 4096 tokens) on a TinyStories text file and save the token ids.

    pip install tokenizers numpy
    curl -L -o TinyStoriesV2-GPT4-valid.txt \
      https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
    python bench/tokenize_tinystories.py TinyStoriesV2-GPT4-valid.txt data/    # -> data/tokens.npy, data/bpe.json
"""
import argparse
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("out_dir")
ap.add_argument("--vocab", type=int, default=4096)
a = ap.parse_args()

text = open(a.text, encoding="utf-8").read()
docs = [d.strip() for d in text.split("<|endoftext|>") if d.strip()]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(docs, trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<|eos|>"],
                                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
ids = []
for e in tok.encode_batch(docs):
    ids.extend(e.ids)
    ids.append(0)
os.makedirs(a.out_dir, exist_ok=True)
np.save(os.path.join(a.out_dir, "tokens.npy"), np.array(ids, dtype=np.uint16))
tok.save(os.path.join(a.out_dir, "bpe.json"))
n_bytes = len(text.encode())
print(f"{len(docs)} stories, {len(ids)} tokens, {n_bytes / len(ids):.2f} bytes per token")
