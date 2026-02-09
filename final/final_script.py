from names import ru_model_names
import sounddevice as sd
import numpy as np
import vosk
from pynput import keyboard
import json
from scipy.io import wavfile
import threading
import cv2
from ultralytics import YOLO
import torch
from vosk import SetLogLevel
SetLogLevel(-1)

class Names:
    def __init__(self):
        self.updated = False
        self.current = []
        self.to_work = True
        self.lock = threading.Lock()
        self.work_lock = threading.Lock()

    def add(self, text):
        index = next((key for key, val in ru_model_names.items() if val == text), None)
        print(f"detected: {text}, id = {index}")
        if index is not None:
            with self.lock:
                self.current.append(index)
                self.updated = True
                
    def replace(self, text):
        index = next((key for key, val in ru_model_names.items() if val == text), None)
        print(f"detected: {text}, id = {index}")
        if index is not None:
            with self.lock:
                self.current = [index]
                self.updated = True
            
    def get_status(self):
        with self.lock:
            return self.updated, self.current.copy()
    
    def get_to_work(self):
        with self.work_lock:
            return self.to_work
        
    def set_to_work(self, to_work):
        with self.work_lock:
            self.to_work = to_work
        
names = Names()

class AudioRecorder:
    __audio_data = []
    __recording = False
    def __init__(self, model_name = "vosk-model-small-ru-0.22", fs = 44100):
        self.fs = fs
        self.__model = vosk.Model(model_name)
        self.__rec = vosk.KaldiRecognizer(self.__model, fs)

    def __recognize_audio(self, audio_data):
        self.__rec.AcceptWaveform(audio_data.tobytes())
        result = self.__rec.Result()
        text = json.loads(result).get("text", "")
        return text

    def __callback(self, indata, frames, time, status):
        if self.__recording:
            self.__audio_data.append(indata.copy())

    def __start_recording(self):
        self.__recording = True
        self.__audio_data = []
        print("Запись начата. Нажмите 's' для остановки.")

    def __stop_recording(self):
        global names
        if self.__recording:
            self.__recording = False
            print("Запись остановлена.")
            audio_array = np.concatenate(self.__audio_data).flatten()
            wavfile.write('output.wav', self.fs, audio_array)
            recognized_text = self.__recognize_audio(audio_array)
            names.replace(recognized_text)
            
    
    def __on_press(self, key):
        try:
            if key == keyboard.KeyCode.from_char('к'):
                self.__start_recording()
                print("Запись активирована.")
            elif key == keyboard.KeyCode.from_char('ы'):
                self.__stop_recording()
                return False
            elif key == keyboard.KeyCode.from_char('й'):
                names.set_to_work(False)
                return False
        except AttributeError:
            pass

    def get_class(self):
        global names
        while(names.get_to_work()):
            with sd.InputStream(callback=self.__callback, channels=1, samplerate=self.fs, dtype='int16') as inputStream:
                print("Нажмите 'r' для начала записи.")
                listener = keyboard.Listener(on_press=self.__on_press)
                listener.start()
                listener.join()

class VideoAnalyzer:
    __to_work = True
    def __init__(self, model_name = "yolo11m_rus.pt", width = 1920, height = 1080):
        self.__model = YOLO(model_name)
        self.__cap = cv2.VideoCapture(0)
        self.__cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.__cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
    def start(self):
        global names
        while self.__cap.isOpened() or self.__to_work:
            # Read a frame from the video
            success, frame = self.__cap.read()

            if success:
                classes = names.get_status()[1]
                results = self.__model.track(frame, persist=True, verbose=False)
                for result in results:
                    for i in range(len(result)):
                        cur_class = result.boxes.cls[i].item()
                        if(cur_class in classes):
                            x1,y1,x2,y2 = result.boxes.xyxy[i].to(torch.int).tolist()
                            frame = cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
                            cv2.putText(frame,
                                        f"{ru_model_names[cur_class]}, id = {result.boxes.id[i].item()}",
                                        (x1, y1-10),
                                        cv2.FONT_HERSHEY_COMPLEX, 0.9, (255,0,0), 2) 
                
                # Display the annotated frame
                cv2.imshow("Tracking", frame)
                cv2.waitKey(1)
                if not names.get_to_work():
                    break
            else:
                # Break the loop if the end of the video is reached
                break
        self.__cap.release()
        cv2.destroyAllWindows()
    
    def stop(self):
        self.__to_work = False;

print(torch.__version__ )

recorder = AudioRecorder()
analyzer = VideoAnalyzer()

analyze_thread = threading.Thread(target=analyzer.start)
analyze_thread.start()  
record_thread = threading.Thread(target=recorder.get_class)
record_thread.start()

analyze_thread.join()
record_thread.join() 