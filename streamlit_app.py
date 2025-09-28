# streamlit_app.py
import streamlit as st
import requests
import os
import tempfile

st.title("ALM Audio Intelligence Prototype")

uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "m4a"])

if uploaded_file:
    # Save uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        temp_path = tmp_file.name

    st.audio(temp_path, format='audio/wav')

    if st.button("Analyze Audio"):
        st.info("Processing audio, please wait...")

        try:
            url = "http://127.0.0.1:8000/analyze"
            with open(temp_path, "rb") as f:
                files = {"file": f}
                response = requests.post(url, files=files)

            if response.status_code == 200:
                result = response.json()
                st.success("Audio processed successfully!")

                # File info
                st.subheader("File Info")
                st.write(f"Filename: {result.get('file')}")
                st.write(f"Duration (s): {result.get('duration_s'):.2f}")

                # ASR transcription
                st.subheader("ASR (Transcription)")
                st.write(result.get("asr", {}).get("text", ""))

                # Language detection
                st.subheader("Language Detection")
                lang = result.get("language", {})
                st.write(f"Detected: {lang.get('detected', 'unknown')}, Confidence: {lang.get('confidence', 0.0):.2f}")

                # Acoustic scene
                st.subheader("Acoustic Scene")
                scene = result.get("acoustic_scene", {})
                st.write(f"Label: {scene.get('label', 'unknown')}, Confidence: {scene.get('confidence', 0.0):.2f}")

                # Location inference
                st.subheader("Location Inference")
                loc = result.get("location_inference", {})
                st.write(f"Label: {loc.get('label', 'unknown')}, Confidence: {loc.get('confidence', 0.0):.2f}")
                st.write(f"Evidence: {loc.get('evidence', [])}")

                # Audio events
                st.subheader("Audio Events")
                events = result.get("audio_events", [])
                if events:
                    for ev in events:
                        st.write(ev)
                else:
                    st.write("No audio events detected.")

                # Speakers
                st.subheader("Speakers & Segments")
                for sp in result.get("speakers", []):
                    st.write(f"Speaker: {sp['speaker_id']}")
                    st.write(f"Emotion: {sp.get('emotion', {}).get('label', 'unknown')} (Confidence: {sp.get('emotion', {}).get('confidence', 0.0):.2f})")
                    segments = sp.get("segments", [])
                    if segments:
                        for seg in segments:
                            st.write(seg)
                    else:
                        st.write("No segments detected.")

            else:
                st.error(f"Error: {response.status_code}")
                st.write(response.json())

        except Exception as e:
            st.error(f"Error connecting to API: {e}")

        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
