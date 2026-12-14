CHARS = "_~ abcdefghijklmnopqrstuvwxyz'.,?!"  # _ = padding, ~ = end of sentence
IDS = {c: i for i, c in enumerate(CHARS)}

def encode(text):
    return [IDS[c] for c in text.lower() if c in IDS and c not in "_~"] + [IDS["~"]]
