from utils import replace_pair, best_pair

def encode(token_ids: list, vocab_dict: dict):
    
    while len(token_ids) >= 2:
        pair_to_replace = best_pair(token_ids, vocab_dict)
        
        if pair_to_replace is None:
            break

        token_ids = replace_pair(pair_to_replace, token_ids, vocab_dict[pair_to_replace])

    return token_ids
