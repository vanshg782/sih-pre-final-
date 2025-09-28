# core/diarization.py
import os
import traceback

# Prefer pyannote if available & HF token provided.
def diarize_audio(wav_path, max_speakers=4):
    try:
        from pyannote.audio import Pipeline
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if hf_token is None:
            # try pipeline without token (may still work if public)
            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=None)
        else:
            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)
        diar = pipeline(wav_path)
        out = []
        spmap = {}
        for turn, _, speaker in diar.itertracks(yield_label=True):
            label = speaker
            out.append({"speaker": label, "start": float(turn.start), "end": float(turn.end)})
        if not out:
            raise Exception("pyannote returned no segments")
        return out
    except Exception as e:
        # fallback: simple VAD segments as single speaker segments
        traceback.print_exc()
        print("pyannote unavailable or failed: using VAD fallback for diarization.")
        from core.vad import get_speech_segments
        segs = get_speech_segments(wav_path)
        out = []
        for i, (s,e) in enumerate(segs):
            out.append({"speaker": f"S{i}", "start": s, "end": e})
        return out

