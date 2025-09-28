# Install required libraries first if not installed:
# pip install torch torchaudio transformers librosa numpy

import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import librosa
import numpy as np

# ----------- Initialize Models -----------
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading Wav2Vec2 model...")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)

# ----------- Audio Event Detection (Placeholder) -----------
def detect_audio_events(waveform):
    rms = np.sqrt(np.mean(waveform**2))
    return ["loud sound detected"] if rms > 0.02 else ["quiet environment"]

# ----------- Reasoning / Context -----------
def reason_about_audio(transcription, events, question):
    """
    Simple reasoning to answer a few question types.
    Extend this function for more complex QA.
    """
    q = question.lower()
    if "where" in q:
        if "airport" in transcription.lower() or "plane" in transcription.lower():
            return "Person is near an airport / boarding area."
        else:
            return "Location unknown."
    elif "sounds" in q:
        return f"Detected sounds: {', '.join(events)}."
    elif "language" in q:
        # Simple detection based on words (can improve with language detection model)
        if any(word in transcription.lower() for word in ["flight", "gate"]):
            return "English"
        elif any(word in transcription for word in ["गेट"]):
            return "Hindi"
        elif any(word in transcription for word in ["فلائٹ"]):
            return "Urdu"
        else:
            return "Unknown language"
    else:
        return "I can answer questions about location, sounds, or language."

# ----------- Process Audio -----------
def process_audio(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0).numpy()  # mono

    if sr != 16000:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Speech recognition
    input_values = processor(waveform, sampling_rate=sr, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        logits = model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.decode(predicted_ids[0])

    # Audio event detection
    events = detect_audio_events(waveform)

    return transcription, events

# ----------- Main Interactive Loop -----------
if __name__ == "__main__":
    audio_path = input("Enter the path to your audio (.wav): ").strip()
    transcription, events = process_audio(audio_path)

    print("\n----- Speech Transcription -----")
    print(transcription)
    print("\n----- Detected Audio Events -----")
    print(events)

    while True:
        question = input("\nAsk a question about the audio (or type 'exit'): ").strip()
        if question.lower() == "exit":
            break
        answer = reason_about_audio(transcription, events, question)
        print("Answer:", answer)
