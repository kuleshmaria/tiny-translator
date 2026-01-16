import torch
from torch.nn import functional as F

import numpy as np

from tokenizer import CustomTokenizer
from transformer import Transformer

import config
import prep

DATASET_PATH = config.DATASET_PATH
IT_TOKENIZER_PATH = config.IT_TOKENIZER_PATH
EN_TOKENIZER_PATH = config.EN_TOKENIZER_PATH
WEIGHTS_PATH = config.WEIGHTS_PATH

model = config.model
vocabulary_size = model["vocabulary_size"]
max_sentence_length = model["max_sentence_length"]

n_samples = model["n_samples"]          # number of sentence pairs
n_epochs = model["n_epochs"]            # number of epochs
batch_size = model["batch_size"]
learning_rate = model["learning_rate"]
checkpoint = config.checkpoint          # save weights every <checkpoint> epoch
save_weights = config.save_weights
save_model = config.save_model

seed = 1
torch.manual_seed(seed)

class TinyTranslator:
    def __init__(self):
        self.model = None
        self.it_tokenizer = None
        self.en_tokenizer = None

    def train(self, load_tokenizers=True):
        """
        Train model
        """
        init_train, init_test, self.it_tokenizer, self.en_tokenizer = prep.init(DATASET_PATH, load_tokenizers, n_samples)

        num_threads = torch.get_num_threads()
        print(f"Current number of threads: {num_threads}")
        print(f"Train on {init_train[:10]}")

        # dataloader
        train_load = torch.utils.data.DataLoader(init_train, batch_size=batch_size, shuffle=True)
        n_batches_train = len(train_load)

        test_load = torch.utils.data.DataLoader(init_test, batch_size=batch_size, shuffle=True)
        n_batches_test = len(test_load)

        # model
        self.model = Transformer()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        loss_fn = F.cross_entropy

        train_loss = 0
        test_loss, best_test_loss = 0, -1

        # train model
        for e in range(1, n_epochs + 1):
            self.model.train()
            for batch_idx, xs in enumerate(train_load):
                # tokenize
                x_en = self.en_tokenizer.encode_batch(xs[0])
                en = torch.tensor([en.ids for en in x_en])
                en_mask = self.en_tokenizer.create_mask(en, is_src=False)

                x_it = self.it_tokenizer.encode_batch(["<S>" + x for x in xs[1]])
                it = torch.tensor([it.ids for it in x_it])
                it_mask = self.it_tokenizer.create_mask(it, is_src=True)

                # forced teaching
                x_targets = self.it_tokenizer.encode_batch([x + "<E>" for x in xs[1]])
                targets = torch.tensor([t.ids for t in x_targets])

                # predict
                logits = self.model(it, it_mask, en, en_mask)
                if e % checkpoint == 0 and batch_idx == 0:
                    predicted_sentence = self.predict(logits, self.it_tokenizer)
                    print("Train ", xs[0][0], xs[1][0], "".join(predicted_sentence))

                # reshape
                B, T, C = logits.shape
                logits = logits.reshape(B * T, C)
                targets = targets.reshape(B * T)

                # compute loss, exclude padding
                loss = loss_fn(logits, targets, ignore_index=self.it_tokenizer.token_to_id("<P>"))
                train_loss += loss.item()

                # backpropagation
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            # validation
            self.model.eval()
            with torch.no_grad():
                for batch_idx, xs in enumerate(test_load):
                    x_en = self.en_tokenizer.encode_batch(xs[0])
                    en = torch.tensor([en.ids for en in x_en])
                    en_mask = self.en_tokenizer.create_mask(en, is_src=False)

                    x_it = self.it_tokenizer.encode_batch(["<S>" + x for x in xs[1]])
                    it = torch.tensor([it.ids for it in x_it])
                    it_mask = self.it_tokenizer.create_mask(it, is_src=True)

                    x_targets = self.it_tokenizer.encode_batch([x + "<E>" for x in xs[1]])
                    targets = torch.tensor([t.ids for t in x_targets])

                    logits = self.model(it, it_mask, en, en_mask)
                    if e % checkpoint == 0 and batch_idx == 0:
                        predicted_sentence = self.predict(logits, self.it_tokenizer)
                        print("Validate ", xs[0][0], xs[1][0], "".join(predicted_sentence))

                    # reshape
                    B, T, C = logits.shape
                    logits = logits.reshape(B * T, C)
                    targets = targets.reshape(B * T)

                    # compute loss, exclude padding
                    loss = loss_fn(logits, targets, ignore_index=self.it_tokenizer.token_to_id("<P>"))
                    test_loss += loss.item()

            # save best results
            if save_weights and (best_test_loss == -1 or best_test_loss > test_loss):
                best_test_loss = test_loss
                self.save_checkpoint(f"checkpoints/weights_{e}.pth")

            if e % checkpoint == 0:
                print(
                    f"Train loss: {train_loss / (checkpoint * n_batches_train)}\nTest loss: {test_loss / (checkpoint * n_batches_test)} at epoch {e}")
                train_loss = 0
                test_loss = 0

        # save model parameters
        if save_model:
            torch.save(self.model.state_dict(), WEIGHTS_PATH)

    def translate(self, translate_from, weights_path=WEIGHTS_PATH):
        """
        Generate translation
        """
        if not self.it_tokenizer or not self.en_tokenizer:
            # load tokenizers
            self.it_tokenizer = CustomTokenizer(load_tokenizers=True, filename=IT_TOKENIZER_PATH)
            self.en_tokenizer = CustomTokenizer(load_tokenizers=True, filename=EN_TOKENIZER_PATH)

        # load model
        if self.model is None:
            print("Load model weights from file")
            self.model = Transformer()
            self.model.load_state_dict(torch.load(weights_path), strict=True)

        xs = [[translate_from], ["<S>"]]

        self.model.eval()
        with torch.no_grad():
            def embed(x):
                return self.model.token_embedding_table(x) + self.model.position_embedding_table(
                    torch.arange(x.shape[1]))

            x_en = self.en_tokenizer.encode_batch(xs[0])
            en = torch.tensor([en.ids for en in x_en])
            e_mask = self.en_tokenizer.create_mask(en, is_src=False)

            x_it = self.it_tokenizer.encode_batch([x for x in xs[1]])
            it = torch.tensor([it.ids for it in x_it])

            e = embed(en)
            for encoder in self.model.encoders:
                e = encoder(e, e_mask)

            tokens = it
            for _ in range(max_sentence_length):
                d = embed(tokens)
                d_mask = torch.tril(torch.ones((d.shape[1], d.shape[1])))
                d_mask = d_mask.masked_fill(d_mask == 0, float('-inf'))
                for decoder in self.model.decoders:
                    d = decoder(d, d_mask, e, e_mask)
                logits = self.model.lin(d)
                next_token = logits.argmax(dim=-1)[:, -1:]
                if next_token.item() == self.it_tokenizer.token_to_id("<E>"):
                    break
                # add predicted token to output sentence
                tokens = torch.concat([tokens, next_token], dim=-1)
            return "".join(self.it_tokenizer.decode(tokens.tolist()[0]))

    def predict(self, logits, tokenizer):
        prediction = logits.argmax(dim=-1).tolist()[0]
        end_token_id = tokenizer.token_to_id("<E>")
        if end_token_id in prediction:
            prediction = prediction[:prediction.index(end_token_id)]
        output = self.it_tokenizer.decode(prediction)
        return output

    def save_checkpoint(self, filename):
        torch.save(self.model.state_dict(), filename)

if __name__ == "__main__":
    translator = TinyTranslator()
    translator.train(load_tokenizers=True)

    words = [translator.translate(w, WEIGHTS_PATH) for w in ["hi", "jump", "who"]]
    print(words)
