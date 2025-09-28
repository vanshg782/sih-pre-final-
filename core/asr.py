# core/asr.py
import whisper
import os
import tempfile

# load a single whisper model instance globally (benefit across requests)
_MODEL = None
def get_whisper_model(name="small"):
    global _MODEL
    if _MODEL is None:
        _MODEL = whisper.load_model(name)
    return _MODEL

def transcribe_whole(wav_path, model_name="small"):
    model = get_whisper_model(model_name)
    # model.transcribe returns dict with text, segments etc.
    result = model.transcribe(wav_path, verbose=False)
    return {"text": result.get("text","").strip(), "segments": result.get("segments",[]), "language": result.get("language", None)}

def transcribe_segments(wav_path, diarization, model_name="small"):
    model = get_whisper_model(model_name)
    out = []
    for sp in diarization:
        s = sp["start"]
        e = sp["end"]
        # use whisper's trim via ffmpeg temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpf:
            tmpname = tmpf.name
        # use ffmpeg through whisper's utils
        # whisper has an internal audio loader; we'll call model.transcribe with timestamps and time offset using -- but simplest: let model transcribe entire file and filter segments in time
        whole = model.transcribe(wav_path, verbose=False)
        for seg in whole.get("segments", []):
            if seg["start"] >= s - 0.05 and seg["end"] <= e + 0.05:
                out.append({"speaker": sp["speaker"], "start": seg["start"], "end": seg["end"], "text": seg["text"], "asr_conf": seg.get("avg_logprob", None)})
    # If no segments found, put empty placeholder
    if not out:
        out = [{"speaker": sp["speaker"], "start": sp["start"], "end": sp["end"], "text": "", "asr_conf": 0.0} for sp in diarization]
    return out

