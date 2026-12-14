import argparse, random
import numpy as np
import tensorflow as tf
from voicecloning import audio, data, text
from voicecloning.encoder import SpeakerEncoder
from voicecloning.tacotron import Tacotron, R

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--encoder", default="encoder.weights.h5")
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default="tacotron.weights.h5")
a = ap.parse_args()

enc = SpeakerEncoder(); enc(np.zeros((1, 160, audio.N_MELS), np.float32)); enc.load_weights(a.encoder)
items = []
for files in data.speakers(a.data).values():
    for wav in files:
        txt = wav.with_suffix(".txt")
        if txt.exists():
            m = audio.mel(audio.load(wav))
            items.append((text.encode(txt.read_text()), m, enc.embed_utterance(m)))
assert items, "no wav/txt pairs found"

model, opt = Tacotron(), tf.keras.optimizers.Adam(1e-3, clipnorm=1.0)
for step in range(1, a.steps + 1):
    batch = random.sample(items, min(a.batch, len(items)))
    tl = max(len(t) for t, _, _ in batch)
    ml = -(-max(len(m) for _, m, _ in batch) // R) * R
    x = np.array([t + [0] * (tl - len(t)) for t, _, _ in batch])
    y = np.stack([np.pad(m, ((0, ml - len(m)), (0, 0)), constant_values=np.log(1e-5)) for _, m, _ in batch])
    s = np.stack([e for _, _, e in batch])
    mask = np.stack([np.arange(ml) < len(m) for _, m, _ in batch]).astype(np.float32)[:, :, None]
    stop_y = np.stack([np.arange(ml // R) >= (len(m) - 1) // R for _, m, _ in batch]).astype(np.float32)
    with tf.GradientTape() as tape:
        before, after, stop, _ = model(x, s, target=tf.constant(y), training=True)
        l1 = tf.reduce_sum((tf.abs(before - y) + tf.abs(after - y)) * mask) / (tf.reduce_sum(mask) * audio.N_MELS)
        bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(stop_y, stop))
        loss = l1 + bce
    opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
    if step % 50 == 0 or step == a.steps:
        print(f"step {step} loss {float(loss):.4f}")
        model.save_weights(a.out)
