import torch
from torch import nn
from torch.nn import functional as F

import config

model = config.model
vocabulary_size = model["vocabulary_size"]         # number of different tokens
max_sentence_length = model["max_sentence_length"]
N = model["N"]                                     # number of encoder/decoder blocks
embed_dim = model["embed_dim"]                     # d_model
n_heads = model["n_heads"]                         # number of heads in the multi-head attention
p_drop = model["p_drop"]                           # dropout probability

class Attention(nn.Module):
    """
    Attention = softmax(QK^T/sqrt(head_dim))*V
    """
    def __init__(self):
        super().__init__()
        head_dim = embed_dim // n_heads
        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)

    def forward(self, q, k, v, mask=None):
        q = self.query(q)                                                            # (B, T, H)
        k = self.key(k)
        v = self.value(v)
        """
        B, T, H = q.shape
        weights = q @ k.transpose(-2, -1) * head_dim ** (-0.5)
        if mask is not None:
            weights += mask
        # normalize
        weights = F.softmax(weights, dim = -1)
        weights = torch.nan_to_num(weights)
        output = weights @ v
        """
        output = F.scaled_dot_product_attention(q, k, v, attn_mask = mask)           # (B, T, H)
        return output

class MultiHeadAttention(nn.Module):
    """
    Block of parallel attention units
    """
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Attention() for _ in range(n_heads)])
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(p=p_drop)

    def forward(self, q, k, v, mask = None):
        x = torch.cat([head(q, k, v, mask = mask) for head in self.heads], dim = -1) # (B, T, M)
        x = self.dropout(self.linear(x))                                             # (B, T, M)
        return x

class FeedForward(nn.Module):
    """
    MLP: max(0, xW1 + b1)W2 + b2
    """
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim), # usually the inner layer is 4 * embed_dim
            nn.ReLU(),
            nn.Linear(2 * embed_dim, embed_dim),
            nn.Dropout(p=p_drop)
        )

    def forward(self, x):
        return self.layers(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.multihead = MultiHeadAttention()
        self.feedforward = FeedForward()
        self.lnorm1 = nn.LayerNorm(embed_dim)
        self.lnorm2 = nn.LayerNorm(embed_dim)

    def forward(self, e, e_mask):
        # add residual connections
        e = self.lnorm1(e + self.multihead(e, e, e, mask = e_mask))
        e = self.lnorm2(e + self.feedforward(e))                                      # (B, T, M)
        return e

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.multihead = MultiHeadAttention()
        self.cross_multihead = MultiHeadAttention()
        self.feedforward = FeedForward()
        self.lnorm1 = nn.LayerNorm(embed_dim)
        self.lnorm2 = nn.LayerNorm(embed_dim)
        self.lnorm3 = nn.LayerNorm(embed_dim)

    def forward(self, d, d_mask, e, e_mask):
        # add residual connections
        d = self.lnorm1(d + self.multihead(d, d, d, mask = d_mask))                  # (B, T, M)
        d = self.lnorm2(d + self.cross_multihead(d, e, e, mask = e_mask))            # (B, T, M)
        d = self.lnorm3(d + self.feedforward(d))                                     # (B, T, M)
        return d

class Transformer(nn.Module):
    """
    Transformer
     B - batch size
     T - sentence length
     V - vocabulary size
     M - model dimension
     H - head dimension
    """
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocabulary_size, embed_dim)
        self.position_embedding_table = nn.Embedding(max_sentence_length, embed_dim)
        self.encoders = [Encoder() for _ in range(N)]
        self.decoders = [Decoder() for _ in range(N)]
        self.lin = nn.Linear(embed_dim, vocabulary_size)

    def forward(self, d, d_mask, e, e_mask):
        d = self.token_embedding_table(d) + self.position_embedding_table(torch.arange(d.shape[1]))  # (B, T, M)
        e = self.token_embedding_table(e) + self.position_embedding_table(torch.arange(e.shape[1]))  # (B, T, M)
        for encoder in self.encoders:
            e = encoder(e, e_mask)
        for decoder in self.decoders:
            d = decoder(d, d_mask, e, e_mask)
        logits = self.lin(d)                                                                         # (B, T, V)
        return logits
