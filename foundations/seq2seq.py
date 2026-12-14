"""LSTM encoder-decoder that learns to reverse a digit sequence (TensorFlow)."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

PAD, START, VOCAB, LEN = 0, 1, 12, 6  # tokens 2..11 are digits 0..9

class Seq2Seq(tf.keras.Model):
    def __init__(self, units=128):
        super().__init__()
        self.embed = layers.Embedding(VOCAB, 32)
        self.encoder = layers.LSTM(units, return_state=True)
        self.decoder = layers.LSTM(units, return_sequences=True, return_state=True)
        self.out = layers.Dense(VOCAB)

    def call(self, inputs):
        """Training pass with teacher forcing."""
        src, dec_in = inputs
        _, h, c = self.encoder(self.embed(src))
        y, _, _ = self.decoder(self.embed(dec_in), initial_state=[h, c])
        return self.out(y)

    def generate(self, src):
        _, h, c = self.encoder(self.embed(src))
        token, result = tf.fill((len(src), 1), START), []
        for _ in range(LEN):
            y, h, c = self.decoder(self.embed(token), initial_state=[h, c])
            token = tf.argmax(self.out(y), axis=-1, output_type=tf.int32)
            result.append(token)
        return tf.concat(result, axis=1).numpy()

def make_data(n, rng):
    src = rng.integers(2, VOCAB, (n, LEN)).astype(np.int32)
    tgt = src[:, ::-1].copy()
    dec_in = np.concatenate([np.full((n, 1), START, np.int32), tgt[:, :-1]], axis=1)
    return src, dec_in, tgt

if __name__ == "__main__":
    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    src, dec_in, tgt = make_data(30000, rng)
    model = Seq2Seq()
    model.compile(tf.keras.optimizers.Adam(5e-3),
                  tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    model.fit((src, dec_in), tgt, batch_size=128, epochs=12, verbose=2)
    test_src, _, test_tgt = make_data(1000, rng)
    acc = (model.generate(test_src) == test_tgt).all(axis=1).mean()
    print(f"exact-sequence accuracy on new data: {acc:.3f}")
