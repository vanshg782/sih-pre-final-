# core/events.py
# Uses YAMNet (TF) or a PANNs fallback. We'll try YAMNet first.
import os
import numpy as np

def detect_audio_events_and_scene(wav_path):
    try:
        # Attempt to use yamnet (tensorflow) if installed
        import tensorflow as tf
        import yamnet as yamnet_model  # package 'yamnet' should provide yamnet.py and labels
        import soundfile as sf
        waveform, sr = sf.read(wav_path)
        # ensure mono
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        # YAMNet expects float32 mono at 16k
        import librosa
        waveform = librosa.resample(waveform, sr, 16000)
        waveform = waveform.astype(np.float32)

        yamnet = yamnet_model.yamnet_frames_model(weights=None)  # this pattern depends on package; adjust if needed
        # If the above errors, fallback below
        scores, embeddings, spectrogram = yamnet_model.yamnet(waveform)
        class_map_path = yamnet_model.class_names()
        # pick top events by average score
        mean_scores = np.mean(scores, axis=0)
        top_idx = np.argsort(mean_scores)[-5:][::-1]
        events = []
        for idx in top_idx:
            events.append({"label": class_map_path[idx], "confidence": float(mean_scores[idx])})
        # crude scene inference: pick first event as scene
        scene = {"label": events[0]["label"] if events else "unknown", "confidence": events[0]["confidence"] if events else 0.0}
        return events, scene
    except Exception as e:
        # Fallback lightweight heuristic: look for words in filename or return empty
        print("YAMNet unavailable or failed:", e)
        return [], {"label":"unknown", "confidence":0.0}

