# core/vad.py
import webrtcvad
import wave
import contextlib
import numpy as np
import io
import soundfile as sf

def read_wave(path):
    data, sr = sf.read(path, dtype='int16')
    if data.ndim>1:
        data = data.mean(axis=1).astype('int16')
    return data.tobytes(), sr

def frame_generator(frame_duration_ms, audio, sample_rate):
    n = int(sample_rate * frame_duration_ms / 1000.0) * 2  # 2 bytes per sample for 16-bit
    offset = 0
    while offset + n <= len(audio):
        yield audio[offset:offset + n]
        offset += n

def vad_collector(sample_rate, frame_duration_ms, padding_duration_ms, vad, frames):
    num_padding_frames = int(padding_duration_ms / frame_duration_ms)
    ring_buffer = []
    triggered = False
    voiced_frames = []
    segments = []
    frame_index = 0
    for frame in frames:
        is_speech = vad.is_speech(frame, sample_rate)
        if not triggered:
            ring_buffer.append((frame_index, frame))
            if len(ring_buffer) > num_padding_frames:
                ring_buffer.pop(0)
            if is_speech:
                triggered = True
                start_index = ring_buffer[0][0]
                voiced_frames.extend([f for _, f in ring_buffer])
                ring_buffer = []
        else:
            voiced_frames.append(frame)
            if not is_speech:
                # match end time
                end_index = frame_index
                # compute times
                start_time = start_index * (frame_duration_ms/1000.0)
                end_time = end_index * (frame_duration_ms/1000.0)
                segments.append((start_time, end_time))
                triggered = False
                voiced_frames = []
        frame_index += 1
    # if triggered at end
    if triggered and voiced_frames:
        start_time = start_index * (frame_duration_ms/1000.0)
        end_time = frame_index * (frame_duration_ms/1000.0)
        segments.append((start_time, end_time))
    return segments

def get_speech_segments(wav_path):
    audio_bytes, sample_rate = read_wave(wav_path)
    vad = webrtcvad.Vad(2)  # aggressiveness 0-3
    frames = list(frame_generator(30, audio_bytes, sample_rate))
    segments = vad_collector(sample_rate, 30, 300, vad, frames)
    # merge tiny segments and cleanup
    merged = []
    for s,e in segments:
        if e - s < 0.1:
            continue
        if merged and s - merged[-1][1] < 0.2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s,e))
    return merged

