# core/location_inference.py
import re

def infer_location(scene, events, asr_text):
    evidence = []
    conf = 0.0
    label = "unknown"

    # rule 1: ASR contains keywords
    text = asr_text.lower() if asr_text else ""
    if "platform" in text or "train" in text or "ticket" in text:
        label = "railway_station"
        evidence.append("ASR contains railway keywords")
        conf += 0.6

    if "gate" in text or "boarding" in text or "flight" in text:
        label = "airport"
        evidence.append("ASR contains airport keywords")
        conf += 0.7

    # rule 2: scene or events
    if scene and scene.get("label"):
        scene_label = scene["label"]
        # map some yamnet labels to scenes
        if any(k in scene_label for k in ["train", "railroad", "station"]):
            label = "railway_station"
            evidence.append(f"acoustic_scene={scene_label}")
            conf += 0.5
        elif any(k in scene_label for k in ["airplane", "jet", "airport"]):
            label = "airport"
            evidence.append(f"acoustic_scene={scene_label}")
            conf += 0.5

    # events evidence
    for ev in events:
        lab = ev.get("label","").lower()
        if "announcement" in lab or "public address" in lab:
            evidence.append("public announcement detected")
            conf += 0.2
        if "horn" in lab or "train horn" in lab:
            evidence.append("train horn detected")
            conf += 0.3
        if "airplane" in lab or "jet" in lab:
            evidence.append("aircraft sound detected")
            conf += 0.4

    conf = min(conf, 0.99)
    if not evidence:
        label = "unknown"
    return label, evidence, conf

