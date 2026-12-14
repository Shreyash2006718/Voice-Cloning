import argparse
import tensorflow as tf
from voicecloning import data
from voicecloning.encoder import SpeakerEncoder, ge2e_loss

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--speakers", type=int, default=16)
ap.add_argument("--utterances", type=int, default=6)
ap.add_argument("--out", default="encoder.weights.h5")
a = ap.parse_args()

spk = data.speakers(a.data)
assert len(spk) >= 2, "need at least 2 speaker folders"
model, opt = SpeakerEncoder(), tf.keras.optimizers.Adam(1e-4, clipnorm=3.0)
for step in range(1, a.steps + 1):
    x, n = data.encoder_batch(spk, a.speakers, a.utterances)
    with tf.GradientTape() as tape:
        emb = tf.reshape(model(x), (n, a.utterances, -1))
        loss = ge2e_loss(emb, model.w, model.b)
    opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
    if step % 50 == 0 or step == a.steps:
        print(f"step {step} loss {float(loss):.4f}")
        model.save_weights(a.out)
