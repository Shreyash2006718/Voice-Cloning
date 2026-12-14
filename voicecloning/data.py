"""Dataset layout: root/<speaker>/<name>.wav with a matching <name>.txt transcript."""
import random
from pathlib import Path
import numpy as np
from . import audio
from .encoder import FRAMES

def speakers(root):
    out = {d.name: sorted(d.rglob("*.wav")) for d in sorted(Path(root).iterdir()) if d.is_dir()}
    return {k: v for k, v in out.items() if v}

def crop(m):
    if len(m) <= FRAMES:
        return np.pad(m, ((0, FRAMES - len(m)), (0, 0)), mode="wrap")
    s = random.randrange(len(m) - FRAMES)
    return m[s:s + FRAMES]

def encoder_batch(spk, n, m):
    chosen = random.sample(list(spk), min(n, len(spk)))
    return np.stack([crop(audio.mel(audio.load(p)))
                     for s in chosen for p in random.choices(spk[s], k=m)]), len(chosen)
