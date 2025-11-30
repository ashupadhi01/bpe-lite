from utils import replace_pair, frequency_dict
import time

def train_bpe(training_corpus: str, num_merges: int) -> dict:
    start_time = time.perf_counter()

    raw_bytes = list(training_corpus.encode("utf-8"))
    vocab_dict = {}
    new_token_id = 256
    
    for merge_idx in range(num_merges):
        freq_dict = frequency_dict(raw_bytes)
        merge_pair = max(freq_dict.items(), key = lambda x: x[1])[0]
        
        vocab_dict[merge_pair] = new_token_id
        raw_bytes = replace_pair(pair = merge_pair, token_ids = raw_bytes, new_id = new_token_id)
        
        new_token_id += 1
        print(f"merge_number: {merge_idx}; merge_pair: {merge_pair}; frequency: {freq_dict[merge_pair]}")

    end_time = time.perf_counter()
    total_training_time = (end_time - start_time) / 60
    print(f"Total training time: {total_training_time:.4f} minutes")      
    
    return vocab_dict

