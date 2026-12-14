"""Compact speaker-conditioned Tacotron: text + d-vector -> log-mel."""
import tensorflow as tf
from tensorflow.keras import layers
from .audio import N_MELS
from .text import CHARS

R = 3  # mel frames predicted per decoder step

class Tacotron(tf.keras.Model):
    def __init__(self, units=256):
        super().__init__()
        self.units = units
        self.embed = layers.Embedding(len(CHARS), 256)
        self.convs = [layers.Conv1D(256, 5, padding="same", activation="relu") for _ in range(3)]
        self.encoder = layers.Bidirectional(layers.LSTM(units // 2, return_sequences=True))
        self.prenet = [layers.Dense(128, activation="relu") for _ in range(2)]
        self.drop = layers.Dropout(0.5)
        self.cell = layers.LSTMCell(units * 2)
        self.q = layers.Dense(128, use_bias=False)
        self.k = layers.Dense(128)
        self.v = layers.Dense(1, use_bias=False)
        self.mel_out = layers.Dense(N_MELS * R)
        self.stop_out = layers.Dense(1)
        self.postnet = [layers.Conv1D(256, 5, padding="same", activation="tanh") for _ in range(4)]
        self.post_out = layers.Conv1D(N_MELS, 5, padding="same")

    def call(self, text, speaker, target=None, max_steps=300, training=False):
        x = self.embed(text)
        for conv in self.convs:
            x = conv(x, training=training)
        memory = self.encoder(x, training=training)
        spk = tf.repeat(speaker[:, None, :], tf.shape(memory)[1], axis=1)
        memory = tf.concat([memory, spk], axis=-1)
        keys = self.k(memory)
        pad = tf.cast(tf.equal(text, 0), tf.float32)[:, :, None]

        batch = tf.shape(text)[0]
        state = [tf.zeros((batch, self.units * 2))] * 2
        context = tf.zeros((batch, memory.shape[-1]))
        prev = tf.zeros((batch, N_MELS))
        steps = target.shape[1] // R if target is not None else max_steps
        mels, stops, aligns = [], [], []
        for t in range(steps):
            p = prev
            for dense in self.prenet:
                p = self.drop(dense(p), training=True)  # kept on at inference, as in the paper
            h, state = self.cell(tf.concat([p, context], -1), state)
            energy = self.v(tf.tanh(keys + self.q(h)[:, None, :])) - 1e9 * pad
            attn = tf.nn.softmax(energy, axis=1)
            context = tf.reduce_sum(attn * memory, axis=1)
            out = tf.concat([h, context], -1)
            frames = tf.reshape(self.mel_out(out), (-1, R, N_MELS))
            stop = self.stop_out(out)
            mels.append(frames); stops.append(stop); aligns.append(attn[:, :, 0])
            prev = target[:, t * R + R - 1] if target is not None else frames[:, -1]
            if target is None and bool(tf.reduce_all(tf.sigmoid(stop) > 0.5)):
                break
        before = tf.concat(mels, axis=1)
        r = before
        for conv in self.postnet:
            r = conv(r, training=training)
        after = before + self.post_out(r)
        return before, after, tf.concat(stops, axis=1), tf.stack(aligns, axis=1)
