import os
import time
import ctypes
import wave
import warnings
import threading
import numpy as np
import soundcard as sc
import sounddevice as sd

SAMPLE_RATE = 16000
RECORD_DIR = os.path.join("meeting", "recordings")
os.makedirs(RECORD_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)

state = {"running": False, "thread": None, "path": None, "started_at": None}


def mix(speaker_frames: list, mic_frames: list):
    speaker_audio = np.concatenate(speaker_frames).reshape(-1)
    if not mic_frames:
        return speaker_audio

    mic_audio = np.concatenate(mic_frames).reshape(-1)
    length = max(len(speaker_audio), len(mic_audio))
    speaker_audio = np.pad(speaker_audio, (0, length - len(speaker_audio)))
    mic_audio = np.pad(mic_audio, (0, length - len(mic_audio)))
    return speaker_audio + mic_audio


def save_wav(path: str, audio):
    samples = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(samples.tobytes())


def record_loop(use_mic: bool):
    ctypes.windll.ole32.CoInitialize(None)
    speaker_frames = []
    mic_frames = []

    speaker = sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)
    mic_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=lambda data, frames, t, status: mic_frames.append(data.copy()),
    )

    if use_mic:
        mic_stream.start()

    with speaker.recorder(samplerate=SAMPLE_RATE, channels=1) as recorder:
        while state["running"]:
            speaker_frames.append(recorder.record(numframes=SAMPLE_RATE // 2))

    mic_stream.close()
    save_wav(state["path"], mix(speaker_frames, mic_frames))
    print(f"Recording saved: {state['path']}")


def start_recording(use_mic: bool = True) -> str:
    state["path"] = os.path.join(RECORD_DIR, f"meeting_{time.strftime('%Y%m%d_%H%M%S')}.wav")
    state["running"] = True
    state["started_at"] = time.time()
    state["thread"] = threading.Thread(target=record_loop, args=(use_mic,), daemon=True)
    state["thread"].start()
    print("Recording started")
    return state["path"]


def stop_recording() -> str:
    state["running"] = False
    state["thread"].join()
    state["started_at"] = None
    return state["path"]


def elapsed() -> int:
    if not state["running"]:
        return 0
    return int(time.time() - state["started_at"])
