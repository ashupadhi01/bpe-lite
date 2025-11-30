import json
from encode import encode
from decode import decode

# use this function to test your encoding, and decoding functionality after training the tokenizer
def test(vocab_dict_path: str, merges_dict_path: str):

    with open(vocab_dict_path, 'r') as f:
        vocab_dict = json.load(f)

    with open(merges_dict_path, 'r') as f:
        merges_dict = json.load(f)

    # change the 'types' of the loaded dicts
    vocab_dict = {eval(k): v for k, v in vocab_dict.items()}
    merges_dict = {int(k): v for k, v in merges_dict.items()}

    while True:
        text = input("Input: ")
        token_ids = list(text.encode('utf-8'))

        encoded_ids = encode(token_ids, vocab_dict)
        print("\nToken IDs: ", encoded_ids)

        decoded_output = decode(merges_dict, encoded_ids)
        print(f"\nDecoded output: {decoded_output}")
        print("--"*7, "\n")


if __name__ == "__main__":
    merges_dict_path = './merges.json'
    vocab_dict_path = './vocab.json'

    test(vocab_dict_path, merges_dict_path)