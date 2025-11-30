import sys
import json

def save_vocab_dict(vocab_dict: dict, file_path: str):
    vocab_dict = {str(k): v for k, v in vocab_dict.items()}

    with open(file_path, 'w') as f:
        json.dump(vocab_dict, f, indent = 2)

def read_file(path: str):
    with open(path, 'r') as f:
        text = f.read()
        print(f"Total number of characters in the entire training corpus of the tokenizer: {len(text)}\n")
        return text
    

def frequency_dict(token_ids: list):
    freq_dict = {}

    for idx in range(len(token_ids) - 1):
        pair = (token_ids[idx], token_ids[idx + 1])

        if pair in freq_dict:
            freq_dict[pair] += 1
        else:
            freq_dict[pair] = 1
    
    return freq_dict

def best_pair(token_ids: list, vocab_dict: dict):
    best_pair = None
    rank = sys.maxsize

    for idx in range(len(token_ids) - 1):
        pair = (token_ids[idx], token_ids[idx + 1])
        
        if vocab_dict.get(pair, sys.maxsize) < rank:
            best_pair = pair
            rank = vocab_dict[pair]
    
    return best_pair

def replace_pair(pair: tuple, token_ids: list, new_id: int) -> list:
    merged_token_ids = []
    seq_length = len(token_ids)
    idx = 0

    while idx < seq_length:
        
        if idx == seq_length - 1:
            merged_token_ids.append(token_ids[idx])
            break
        
        existing_pair = (token_ids[idx], token_ids[idx + 1])
        
        if existing_pair == pair:
            merged_token_ids.append(new_id)
            idx += 1
        else:
            merged_token_ids.append(token_ids[idx])
        
        idx += 1
    
    return merged_token_ids

def build_merges_dict(vocab_json_path: str):
    with open(vocab_json_path, 'r') as f:
        
        data = json.load(f)
        data = {eval(k): v for k, v in data.items()}
        data_rev = {v: k for k, v in data.items()}
        print("Number of merges: ", len(data))
        
        merges_dict = {}

        for byte_pair in data.keys():
            try:
                print(byte_pair)
                raw_bytes = list(byte_pair)

                while True:
                    flag = True
                    
                    for idx in range(len(raw_bytes)):
                        if raw_bytes[idx] > 255:
                            raw_bytes[idx: idx + 1] = list(data_rev[raw_bytes[idx]])
                            flag = False
                            break
                    
                    if flag:
                        break
                
                chunk = bytes(raw_bytes).decode('utf-8')
                merges_dict[data[byte_pair]] = chunk

            except UnicodeDecodeError:
                print("<UNK>")
                merges_dict[data[byte_pair]] = "<UNK>"
                continue
    
    return merges_dict




