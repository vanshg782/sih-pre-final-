# app.py
import os
import traceback
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from utils.audio import save_temp_wav, load_wave_16k
from core.vad import get_speech_segments
from core.diarization import diarize_audio
from core.asr import transcribe_segments, transcribe_whole
from core.language import detect_language_from_text
from core.emotion import predict_emotion_for_segments
from core.events import detect_audio_events_and_scene
from core.location_inference import infer_location
from datetime import datetime

app = FastAPI(title="ALM Audio Intelligence Prototype")

# Enable CORS (for frontend testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ALM Audio Intelligence API is running"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    tmp_wav = None
    try:
        # Save uploaded file to temp WAV (16kHz mono)
        tmp_wav = save_temp_wav(await file.read(), suffix=os.path.splitext(file.filename)[1] or ".wav")
        y, sr = load_wave_16k(tmp_wav)
        duration_s = len(y) / sr

        # 1. VAD -> coarse speech segments
        try:
            speech_segments = get_speech_segments(tmp_wav)
        except Exception:
            speech_segments = []
            print("VAD failed, returning empty segments")

        # 2. Diarization -> speaker segments
        try:
            diarization = diarize_audio(tmp_wav)
        except Exception:
            diarization = [{"speaker": "S0", "start": 0.0, "end": duration_s}]
            print("Diarization failed, using VAD fallback")

        # 3. ASR -> whole + per speaker
        try:
            asr_whole = transcribe_whole(tmp_wav)
            asr_segments = transcribe_segments(tmp_wav, diarization)
        except Exception:
            asr_whole = {"text": "", "segments": []}
            asr_segments = []
            print("ASR failed, returning empty transcription")

        # 4. Language detection
        language, lang_conf = detect_language_from_text(asr_whole.get("text", ""))

        # 5. Emotion detection
        try:
            emotions = predict_emotion_for_segments(tmp_wav, diarization)
        except Exception:
            emotions = []
            print("Emotion detection failed")

        # 6. Audio events & scene
        try:
            events, scene = detect_audio_events_and_scene(tmp_wav)
        except Exception:
            events, scene = [], {"label": "unknown", "confidence": 0.0}
            print("Audio event/scene detection failed")

        # 7. Location inference
        try:
            location_label, evidence, loc_conf = infer_location(scene, events, asr_whole.get("text", ""))
        except Exception:
            location_label, evidence, loc_conf = "unknown", [], 0.0
            print("Location inference failed")

        # Build response
        response = {
            "file": file.filename,
            "analyzed_at": datetime.utcnow().isoformat() + "Z",
            "duration_s": duration_s,
            "language": {"detected": language, "confidence": lang_conf},
            "acoustic_scene": {"label": scene.get("label"), "confidence": scene.get("confidence")},
            "location_inference": {"label": location_label, "evidence": evidence, "confidence": loc_conf},
            "audio_events": events,
            "asr": asr_whole,
            "speakers": []
        }

        for sp in diarization:
            sp_id = sp["speaker"]
            segs = [s for s in asr_segments if s["speaker"] == sp_id]
            emotion = next((e for e in emotions if e["speaker"] == sp_id), {"label": "unknown", "confidence": 0.0})
            response["speakers"].append({
                "speaker_id": sp_id,
                "segments": segs,
                "emotion": emotion,
            })

        return JSONResponse(response)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error while processing frame: {str(e)}")

    finally:
        # Cleanup temporary file
        if tmp_wav and os.path.exists(tmp_wav):
            os.remove(tmp_wav)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
