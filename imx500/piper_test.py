import subprocess
import tempfile
import os


PIPER_BIN = "/home/jessio/piper/piper/piper"
PIPER_MODEL = "/home/jessio/piper/piper/en_US-lessac-medium.onnx"
AUDIO_DEVICE = "plughw:2,0"


def speak(text):
    print("Theo says:", text)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name

    try:
        subprocess.run(
            [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", wav_path],
            input=text,
            text=True,
            check=True
        )

        subprocess.run(
            ["aplay", "-D", AUDIO_DEVICE, wav_path],
            check=True
        )

    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


speak("Hello Jessio. my name is Theo")
