import argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from voicecloning import audio, data
from voicecloning.encoder import SpeakerEncoder

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--encoder", default="encoder.weights.h5")
ap.add_argument("--out", default="speakers_pca.png")
a = ap.parse_args()

enc = SpeakerEncoder(); enc(np.zeros((1, 160, audio.N_MELS), np.float32)); enc.load_weights(a.encoder)
names, vecs = [], []
for name, files in list(data.speakers(a.data).items())[:10]:
    for f in files[:20]:
        names.append(name); vecs.append(enc.embed_utterance(audio.mel(audio.load(f))))
pts = PCA(2).fit_transform(np.stack(vecs))
for name in sorted(set(names)):
    idx = [i for i, n in enumerate(names) if n == name]
    plt.scatter(*pts[idx].T, label=name, s=15)
plt.legend(); plt.title("Speaker d-vectors (PCA)"); plt.savefig(a.out, dpi=150)
