# data
DATASET_PATH =      "tatoeba/en-it.txt"
IT_TOKENIZER_PATH = "tokenizer/it_tokenizer_1000.json"
EN_TOKENIZER_PATH = "tokenizer/en_tokenizer_1000.json"
WEIGHTS_PATH =      "checkpoints/weights.pth"

# model
SMALL_MODEL = {
    "vocabulary_size":    8000,
    "max_sentence_length":  50,
    "embed_dim":           256,
    "n_heads":               4,
    "N":                     3,
    "p_drop":              0.2,
    "n_samples":         40000,
    "n_epochs":             50,
    "batch_size":           64,
    "learning_rate":      1e-3,
}

TINY_OVERFITTING_MODEL = {
    "vocabulary_size":    1000,
    "max_sentence_length":  30,
    "embed_dim":           128,
    "n_heads":               1,
    "N":                     1,
    "p_drop":              0.0,
    "n_samples":            10,
    "n_epochs":            500,
    "batch_size":            2,
    "learning_rate":      1e-4,
}

model = TINY_OVERFITTING_MODEL

checkpoint = 20
save_weights = False
save_model = True
