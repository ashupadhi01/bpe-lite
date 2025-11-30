def decode(merges_dict: dict, token_ids: list) -> list[str]:

    decoded_str = ""
    chunks = []
    
    for token_id in token_ids:
        if token_id < 256:
            chunk = bytes([token_id]).decode('utf-8')
        else:
            chunk = merges_dict[token_id]
        
        chunks.append(chunk)
        decoded_str += chunk

    print(f"Chunks: {chunks}")        
    return decoded_str
