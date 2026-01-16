from torch.utils.data import Dataset

from tokenizer import CustomTokenizer

import config

IT_TOKENIZER_PATH = config.IT_TOKENIZER_PATH
EN_TOKENIZER_PATH = config.EN_TOKENIZER_PATH

class TranslationDataset(Dataset):
    def __init__(self, dataset, n_samples=None):
        if n_samples is not None:
            dataset = dataset[:n_samples]
        self.dataset = dataset

    def split(self, test_size = 0.2):
        assert 0 <= test_size <= 1
        n_samples = len(self.dataset)
        n = int(n_samples * (1 - test_size))
        return self.dataset[:n], self.dataset[n:]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

def load_dataset(filename):
    with open(filename) as f:
        lines = f.readlines()
        en_txt = [line.split("\t")[0] for line in lines]
        it_txt = [line.split("\t")[1] for line in lines]
    return en_txt, it_txt

def prepare_dataset(translate_from, translate_to):
    """
    Prepare dataset
     - convert to lowercase
     - remove special characters
     - remove duplicates
    """
    en_txt, it_txt = translate_from, translate_to

    prep_table = str.maketrans("", "", "?!.")
    prep = lambda word: word.lower().translate(prep_table)

    # remove duplicates
    dataset = []
    unique_it, unique_en = set([]), set([])
    for i, e in zip(it_txt, en_txt):
        # change to lowercase and remove special characters
        i, e = prep(i), prep(e)
        if i in unique_it or e in unique_en:
            continue
        unique_it.add(i)
        unique_en.add(e)
        dataset.append((e, i))
    return dataset

def split(dataset, n_samples):
    """
    Split the dataset into a training and a testing dataset
    """
    ds = TranslationDataset(dataset, n_samples=n_samples)
    train_set, test_set = ds.split()
    return train_set, test_set

def init(dataset_path, load_tokenizers=True, n_samples=10):
    # load dataset
    en_txt, it_txt = load_dataset(dataset_path)
    dataset = prepare_dataset(translate_from=en_txt, translate_to=it_txt)

    # load tokenizers
    it_tokenizer = CustomTokenizer(load_tokenizers, txt=it_txt, filename=IT_TOKENIZER_PATH)
    en_tokenizer = CustomTokenizer(load_tokenizers, txt=en_txt, filename=EN_TOKENIZER_PATH)

    # split dataset
    train_set, test_set = split(dataset, n_samples=n_samples)

    print(f"Dataset: {dataset[:5]}")
    print(f"Train {len(train_set)} Test {len(test_set)}")

    return train_set, test_set, it_tokenizer, en_tokenizer
