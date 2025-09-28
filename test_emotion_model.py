from speechbrain.pretrained import EncoderClassifier

model = EncoderClassifier.from_hparams(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    savedir="tmp_models/emotion",
    run_opts={"device":"cpu"},
    skip_validation=True,
    strategy="copy"  # <--- copy files instead of symlink
)
print("✅ Emotion model loaded successfully")
