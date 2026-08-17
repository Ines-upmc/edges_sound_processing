### `preprocess.py`

import librosa
import numpy as np
import matplotlib.pyplot as plt

def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    y = librosa.effects.preemphasis(y)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    return log_mel

if __name__ == "__main__":
    spec = preprocess_audio("data/sample_audio.wav")
    plt.imshow(spec, aspect='auto', origin='lower')
    plt.title("Mel-Spectrogram")
    plt.show()
