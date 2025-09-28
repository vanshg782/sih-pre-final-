# utils/audio.py
import os, uuid
import soundfile as sf
import librosa
from pydub import AudioSegment

TMP_DIR = "tmp_audio"
os.makedirs(TMP_DIR, exist_ok=True)

def save_temp_wav(file_bytes: bytes, suffix=".wav"):
    """
    Save uploaded file bytes to a temporary WAV file (16kHz mono).
    Supports mp3, m4a, wav, etc.
    Returns the path to the WAV file.
    """
    # Save initial file
    fname = os.path.join(TMP_DIR, f"{uuid.uuid4().hex}{suffix}")
    with open(fname, "wb") as f:
        f.write(file_bytes)

    # Convert to WAV if not WAV
    if not fname.lower().endswith(".wav"):
        wav_path = fname + ".wav"
        audio = AudioSegment.from_file(fname)
        audio = audio.set_channels(1).set_frame_rate(16000)  # mono + 16kHz
        audio.export(wav_path, format="wav")
        os.remove(fname)
        fname = wav_path
    else:
        # Even if already WAV, ensure 16kHz mono
        y, sr = librosa.load(fname, sr=None, mono=True)
        if sr != 16000:
            wav_resampled = fname.replace(".wav", "_16k.wav")
            y_resampled = librosa.resample(y, orig_sr=sr, target_sr=16000)
            sf.write(wav_resampled, y_resampled, 16000)
            os.remove(fname)
            fname = wav_resampled

    return fname

def load_wave_16k(wav_path, target_sr=16000):
    """Load WAV file as 16kHz mono waveform."""
    y, sr = librosa.load(wav_path, sr=target_sr, mono=True)
    return y, target_sr

def save_wave(y, sr, out_path):
    """Save waveform to WAV file."""
    sf.write(out_path, y, sr)
