import torch
import torchaudio
import numpy as np
import os

_MODEL = None

def load_emotion_model():
    """
    Load SpeechBrain pretrained SER model in a Windows-safe way.
    Uses strategy="copy" to avoid symlink issues on Windows.
    """
    global _MODEL
    if _MODEL is None:
        try:
            from speechbrain.inference import EncoderClassifier  # Windows-safe import
            save_dir = os.path.join(os.getcwd(), "tmp_models", "emotion")
            os.makedirs(save_dir, exist_ok=True)

            _MODEL = EncoderClassifier.from_hparams(
                source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
                savedir=save_dir,
                strategy="copy",          # copy files instead of symlink
                skip_validation=True,
                run_opts={"device": "cpu"}  # force CPU
            )
            print("✅ Emotion model loaded successfully.")
        except Exception as e:
            print("❌ Could not load SpeechBrain model:", e)
            _MODEL = None
    return _MODEL


def predict_emotion_for_segments(wav_path, diarization):
    """
    Predict emotions for each diarized speaker segment.
    Returns list of dicts: {"speaker": str, "label": str, "confidence": float}
    """
    model = load_emotion_model()
    out = []

    if model is None:
        print("⚠️ Emotion model not loaded. Returning neutral for all speakers.")
        for sp in diarization:
            out.append({"speaker": sp["speaker"], "label": "neutral", "confidence": 0.25})
        return out

    # Load audio
    waveform, sr = torchaudio.load(wav_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
        sr = 16000

    for sp in diarization:
        s_frame = int(sp["start"] * sr)
        e_frame = int(sp["end"] * sr)
        seg = waveform[:, s_frame:e_frame]

        # Skip very short segments (<0.5s)
        if seg.numel() == 0 or (e_frame - s_frame) < sr // 2:
            print(f"Skipping too short segment for speaker {sp['speaker']}")
            out.append({"speaker": sp["speaker"], "label": "unknown", "confidence": 0.0})
            continue

        # Normalize and reshape
        seg = seg.float()
        max_val = torch.max(torch.abs(seg))
        if max_val > 0:
            seg = seg / max_val
        seg = seg.unsqueeze(0)  # add batch dimension

        try:
            # Predict emotion
            scores, index, text_lab = model.classify_batch(seg)
            probs = torch.nn.functional.softmax(scores, dim=-1).squeeze().cpu().numpy()
            idx = int(index.squeeze().cpu().numpy())
            label = text_lab[idx]
            conf = float(probs[idx])

            out.append({"speaker": sp["speaker"], "label": label, "confidence": conf})
            print(f"Speaker {sp['speaker']} predicted: {label} (conf: {conf:.2f})")

        except Exception as e:
            print(f"❌ Emotion prediction failed for {sp['speaker']}: {e}")
            out.append({"speaker": sp["speaker"], "label": "neutral", "confidence": 0.0})

    return out
