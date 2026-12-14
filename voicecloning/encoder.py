"""LSTM speaker encoder producing d-vectors, trained with GE2E loss."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from .audio import N_MELS

FRAMES = 160

class SpeakerEncoder(tf.keras.Model):
    def __init__(self, hidden=256, dim=256):
        super().__init__()
        self.lstms = [layers.LSTM(hidden, return_sequences=True),
                      layers.LSTM(hidden, return_sequences=True),
                      layers.LSTM(hidden)]
        self.proj = layers.Dense(dim)
        self.w = tf.Variable(10.0)
        self.b = tf.Variable(-5.0)

    def call(self, x):
        for lstm in self.lstms:
            x = lstm(x)
        return tf.math.l2_normalize(self.proj(x), axis=-1)

    def embed_utterance(self, m):
        """Average d-vectors over 50%-overlapping windows of a mel spectrogram."""
        if len(m) < FRAMES:
            m = np.pad(m, ((0, FRAMES - len(m)), (0, 0)), mode="wrap")
        starts = range(0, len(m) - FRAMES + 1, FRAMES // 2)
        windows = np.stack([m[s:s + FRAMES] for s in starts])
        return tf.math.l2_normalize(tf.reduce_mean(self(windows), axis=0)).numpy()

def ge2e_loss(emb, w, b):
    """emb: (speakers N, utterances M >= 2, dim), L2-normalised."""
    n, m = tf.shape(emb)[0], tf.shape(emb)[1]
    total = tf.reduce_sum(emb, axis=1)                       # (N, D)
    centroids = tf.math.l2_normalize(total, axis=-1)
    own = tf.math.l2_normalize(total[:, None, :] - emb, axis=-1)  # leave-one-out
    sim = tf.einsum("nmd,kd->nmk", emb, centroids)           # (N, M, N)
    own_sim = tf.reduce_sum(emb * own, axis=-1)              # (N, M)
    mask = tf.one_hot(tf.range(n), n)[:, None, :]            # (N, 1, N)
    sim = sim * (1 - mask) + own_sim[:, :, None] * mask
    labels = tf.repeat(tf.range(n), m)
    logits = tf.reshape(tf.maximum(w, 1e-6) * sim + b, (-1, n))
    return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits))
