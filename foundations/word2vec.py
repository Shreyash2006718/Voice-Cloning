"""Skip-gram Word2Vec with negative sampling, NumPy only.
Usage: python foundations/word2vec.py [corpus.txt]"""
import re, sys
import numpy as np

TOY = ("the king rules the kingdom . the queen rules the kingdom . "
       "the dog chases the cat . the cat chases the mouse . ") * 200

def pairs(ids, window, rng):
    for i, centre in enumerate(ids):
        w = rng.integers(1, window + 1)
        for j in range(max(0, i - w), min(len(ids), i + w + 1)):
            if j != i:
                yield centre, ids[j]

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

def train(text, dim=50, window=2, negatives=5, epochs=3, lr=0.025, seed=0):
    rng = np.random.default_rng(seed)
    words = re.findall(r"[a-z']+", text.lower())
    vocab, ids, counts = np.unique(words, return_inverse=True, return_counts=True)
    noise = counts ** 0.75
    noise = noise / noise.sum()
    W = (rng.random((len(vocab), dim)) - 0.5) / dim   # centre vectors
    C = np.zeros((len(vocab), dim))                   # context vectors
    for epoch in range(epochs):
        total = n = 0
        for centre, context in pairs(ids, window, rng):
            targets = np.r_[context, rng.choice(len(vocab), negatives, p=noise)]
            labels = np.r_[1.0, np.zeros(negatives)]
            v = W[centre].copy()
            p = sigmoid(C[targets] @ v)
            g = p - labels
            W[centre] -= lr * (g @ C[targets])
            np.add.at(C, targets, -lr * np.outer(g, v))  # safe with repeated targets
            total -= np.log(np.where(labels == 1, p, 1 - p) + 1e-9).sum()
            n += 1
        print(f"epoch {epoch + 1} loss {total / n:.4f}")
    return vocab.tolist(), W

def nearest(word, vocab, W, k=3):
    U = W / np.linalg.norm(W, axis=1, keepdims=True)
    order = np.argsort(-(U @ U[vocab.index(word)]))
    return [vocab[i] for i in order if vocab[i] != word][:k]

if __name__ == "__main__":
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else TOY
    vocab, W = train(text)
    word = "king" if "king" in vocab else vocab[0]
    print(word, "->", nearest(word, vocab, W))
