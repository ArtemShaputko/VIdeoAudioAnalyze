import numpy as np
import sounddevice as sd
import vosk
import json
from vosk import SetLogLevel
SetLogLevel(-1)

sample_rate = 16000
duration = 5 

# Функция для записи аудио
def record_audio(duration, sample_rate):
    print("Recording...")
    audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
    sd.wait()  # Ждем, пока запись завершится
    print("Recording complete.")
    return audio_data.flatten()

# Функция для распознавания речи
def recognize_audio(audio_data, sample_rate):
    model = vosk.Model("vosk-model-small-ru-0.22")
    rec = vosk.KaldiRecognizer(model, sample_rate)

    # Распознавание речи
    rec.AcceptWaveform(audio_data.tobytes())
    result = rec.Result()
    text = json.loads(result).get("text", "")
    return text

# Запись и распознавание
audio_data = record_audio(duration, sample_rate)
recognized_text = recognize_audio(audio_data, sample_rate)
print("Recognized text:", recognized_text)