# core/language.py
from langdetect import detect_langs

def detect_language_from_text(text):
    if not text or text.strip()=="":
        return ("unknown", 0.0)
    try:
        langs = detect_langs(text)
        if not langs:
            return ("unknown", 0.0)
        primary = langs[0]
        code = primary.lang
        conf = primary.prob
        return (code, float(conf))
    except Exception:
        return ("unknown", 0.0)

