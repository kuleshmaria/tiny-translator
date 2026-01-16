import torch

import tokenizers
from tokenizers import Tokenizer, trainers, models

import config

model = config.model
vocabulary_size = model["vocabulary_size"]         # number of different tokens

class CustomTokenizer:
    def __init__(self, load_tokenizers=False, filename=None, txt=None):
        self.tokenizer = Tokenizer(models.BPE())
        if load_tokenizers:
            assert filename
            print(f"Load tokenizer from {filename}")
            self.load(filename)
        else:
            assert txt
            # train tokenizers
            self.train(txt, vocabulary_size, filename)

        assert (self.tokenizer.get_vocab_size() == vocabulary_size)

        # enable padding
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<P>"))

    def encode_batch(self, tokens):
        return self.tokenizer.encode_batch(tokens)

    def decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def create_mask(self, x, is_src=False):
        # mask padding
        padding = torch.zeros(x.shape).masked_fill(x == self.tokenizer.token_to_id("<P>"), float('-inf'))
        mask = padding.unsqueeze(1)
        if is_src:
            # mask future tokens
            causal_mask = torch.tril(torch.ones((x.shape[1], x.shape[1])))
            mask = mask.masked_fill(causal_mask == 0, float('-inf'))
        return mask

    def token_to_id(self, token):
        return self.tokenizer.token_to_id(token)

    def train(self, txt, vocab_size, output_file):
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<S>", "<E>", "<P>"]
        )
        self.tokenizer.train_from_iterator(txt, trainer)
        self.tokenizer.save(output_file)

    def load(self, filename):
        self.tokenizer = tokenizers.Tokenizer.from_file(filename)
