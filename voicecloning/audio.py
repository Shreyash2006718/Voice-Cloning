import numpy as np
import librosa

SR, N_FFT, HOP, WIN, N_MELS = 16000, 1024, 256, 1024, 80

def load(path):
    wav, _ = librosa.load(path, sr=SR)
    wav, _ = librosa.effects.trim(wav, top_db=30)
    return wav / max(float(np.abs(wav).max(initial=0)), 1e-6) * 0.95

def mel(wav):
    """Log-mel spectrogram, shape (frames, N_MELS)."""
    m = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                       win_length=WIN, n_mels=N_MELS, power=1.0)
    return np.log(np.maximum(m, 1e-5)).T.astype(np.float32)

def mel_to_wav(m, n_iter=60):
    """Griffin-Lim baseline vocoder."""
    return librosa.feature.inverse.mel_to_audio(np.exp(m).T, sr=SR, n_fft=N_FFT,
        hop_length=HOP, win_length=WIN, power=1.0, n_iter=n_iter)
