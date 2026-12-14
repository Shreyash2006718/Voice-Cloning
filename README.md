# Voice Cloning System

Speaker-conditioned speech synthesis in TensorFlow.

reference audio -> LSTM speaker encoder (d-vector) -> Tacotron (text to mel) -> vocoder

## Status
| Part | State |
|---|---|
| LSTM speaker encoder + GE2E loss | implemented |
| PCA view of speaker embeddings | implemented |
| Tacotron text-to-mel | implemented |
| Vocoder | Griffin-Lim baseline |
| WaveRNN integration | not yet implemented |
| Trained weights | not included |

## Foundations
    python foundations/word2vec.py     # skip-gram, NumPy
    python foundations/seq2seq.py      # LSTM encoder-decoder, TensorFlow

## Setup
    pip install -r requirements.txt
    python tests/smoke.py

## Data
`data/<speaker>/<clip>.wav` plus `<clip>.txt`. LibriSpeech or VCTK work after arranging into this layout.

## Run
    python train_encoder.py data
    python plot_pca.py data
    python train_tacotron.py data
    python clone.py reference.wav "hello world"

A GPU is strongly recommended. Only clone voices with the speaker's consent.
