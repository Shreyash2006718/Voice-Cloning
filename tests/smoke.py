"""Shape/pipeline check on random data. Says nothing about audio quality."""
import sys; sys.path.insert(0, ".")
import numpy as np, tensorflow as tf
from voicecloning import audio, text
from voicecloning.encoder import SpeakerEncoder, ge2e_loss
from voicecloning.tacotron import Tacotron

wav = np.random.randn(audio.SR * 2).astype(np.float32) * 0.1
m = audio.mel(wav)
assert m.shape[1] == audio.N_MELS
enc = SpeakerEncoder()
d = enc.embed_utterance(m)
assert d.shape == (256,)
e = tf.math.l2_normalize(tf.random.normal((3, 4, 256)), -1)
assert np.isfinite(ge2e_loss(e, enc.w, enc.b))
ids = np.array([text.encode("hello")])
taco = Tacotron()
_, post, _, _ = taco(ids, d[None], target=tf.zeros((1, 12, 80)))
assert post.shape == (1, 12, 80)
_, post, _, _ = taco(ids, d[None], max_steps=4)
assert len(audio.mel_to_wav(post[0].numpy(), n_iter=2)) > 0
print("OK")
