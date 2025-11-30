# This file orchestrates all of the different components to train the 'bpe' on any given piece of text
import json
from train import train_bpe
from utils import save_vocab_dict, build_merges_dict, read_file

# defining the file paths
training_file_path = "/home/molyb/code/bigram/war_and_peace.txt"
vocab_dict_path = './vocab.json'
merges_dict_path = './merges.json'

# reads the training corpus, and load it as a string to memory 
text = read_file(training_file_path)

# calls the 'train' function with the preferred parameters
vocab_dict = train_bpe(training_corpus = text, num_merges = 50000)

# stringifies the key of vocab_dict i.e. a tuple, and dumps it into the given .json file
save_vocab_dict(vocab_dict, vocab_dict_path)

# build the merges dict which is a lookup table for each 'token_id', and the 'utf-8' chunk it decomposes to
merges_dict = build_merges_dict(vocab_dict_path)

# dump the merges_dict in a json file which will be later used for decoding
with open(merges_dict_path, 'w') as f:
    json.dump(merges_dict, f, indent = 2)
