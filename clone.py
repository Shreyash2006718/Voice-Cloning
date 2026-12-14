import argparse
import numpy as np
import soundfile as sf
from voicecloning import audio, text
from voicecloning.encoder import SpeakerEncoder
from voicecloning.tacotron import Tacotron

ap = argparse.ArgumentParser()
ap.add_argument("reference"); ap.add_argument("sentence")
ap.add_argument("--encoder", default="encoder.weights.h5")
ap.add_argument("--tacotron", default="tacotron.weights.h5")
ap.add_argument("--out", default="cloned.wav")
a = ap.parse_args()

enc = SpeakerEncoder(); enc(np.zeros((1, 160, audio.N_MELS), np.float32)); enc.load_weights(a.encoder)
speaker = enc.embed_utterance(audio.mel(audio.load(a.reference)))[None]
ids = np.array([text.encode(a.sentence)])
model = Tacotron(); model(ids, speaker, max_steps=1); model.load_weights(a.tacotron)
_, mel, _, _ = model(ids, speaker)
sf.write(a.out, audio.mel_to_wav(mel[0].numpy()), audio.SR)
print("saved", a.out)
