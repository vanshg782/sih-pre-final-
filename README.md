ALM Audio Intelligence Prototype
================================

What this repository does:
- Accepts an audio file via FastAPI `/analyze`
- Performs VAD, optional diarization, ASR (Whisper), emotion classification, audio event detection, acoustic scene, language detection, and a rule-based "nearby location" inference
- Returns a JSON report with timestamps, speaker segments, emotions, events and inferred location evidence

Quick start:
1. Create a virtualenv and install requirements:
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt

2. (Optional) Set environment variables:
   - HF_TOKEN: your Hugging Face token for pyannote models if you want high-quality diarization
     export HF_TOKEN="hf_xxx"

3. Run:
   uvicorn app:app --reload --port 8000

4. Test:
   curl -X POST "http://127.0.0.1:8000/analyze" -F "file=@/path/to/audio.wav"

Notes:
- On first run models will download.
- For production, move model loading outside request path, and add batching & caching.

