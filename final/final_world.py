import sounddevice as sd
import numpy as np
import vosk
from pynput import keyboard
import json
from scipy.io import wavfile
import threading
import cv2
from ultralytics import YOLOWorld
from ultralytics.utils.plotting import Colors
import argostranslate.translate as translate
import torch
from names import en_model_names
import time
from vosk import SetLogLevel
SetLogLevel(-1)

class Names:
    def __init__(self):
        self.translater = translate.get_translation_from_codes(from_code="ru", to_code="en")
        self.colors = Colors()
        self.updated = True
        self.current = {"бутылка": "bottle", "телефон": "phone", "наушники": "headphones", "карандаш": "pencil"}
        self.to_work = True
        self.lock = threading.Lock()
        self.work_lock = threading.Lock()
                
    def place(self, ru_text):
        if ru_text is not None:
            translates = self.translater.hypotheses(ru_text)
            common = [x.value for x in translates if x.value in en_model_names]
            en_text = common[0] if common else translates[0].value
            with self.lock:
                self.current = {}
                self.current[ru_text] = en_text
                self.updated = True
                
    def add(self, ru_text):
        if ru_text is not None:
            start_time = time.time()
            translates = self.translater.hypotheses(ru_text)
            common = [x.value for x in translates if x.value in en_model_names]
            en_text = common[0] if common else translates[0].value
            print(f"translated: {en_text}, time = {time.time()-start_time}")
            with self.lock:
                self.current[ru_text] = en_text
                self.updated = True
            
    def get_names(self):
        with self.lock:
            last_updated = self.updated
            self.updated = False
            return last_updated, self.current.copy()
    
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
    __to_add = False
    def __init__(self, model_name = "vosk-model-small-ru-0.22", fs = 44100):
        self.fs = fs
        self.__model = vosk.Model(model_name)
        self.__rec = vosk.KaldiRecognizer(self.__model, fs)

    def __recognize_audio(self, audio_data):
        start_time = time.time()
        self.__rec.AcceptWaveform(audio_data.tobytes())
        result = self.__rec.Result()
        text = json.loads(result).get("text", "")
        print(f"Speech recognition time: {time.time()-start_time}")
        return text

    def __callback(self, indata, frames, time, status):
        if self.__recording:
            self.__audio_data.append(indata.copy())

    def __start_recording(self):
        self.__recording = True
        self.__audio_data = []
        print("Запись начата. Нажмите 'с' для остановки.")

    def __stop_recording(self):
        global names
        if self.__recording:
            self.__recording = False
            print("Запись остановлена.")
            audio_array = np.concatenate(self.__audio_data).flatten()
            wavfile.write('output.wav', self.fs, audio_array)
            recognized_text = self.__recognize_audio(audio_array)
            print("recognized text: " + recognized_text)
            if self.__to_add:
                names.add(recognized_text)
            else:
                names.place(recognized_text)
            
    
    def __on_press(self, key):
        try:
            if key == keyboard.KeyCode.from_char('з') or key == keyboard.KeyCode.from_char('д'):
                self.__to_add = key == keyboard.KeyCode.from_char('д')
                self.__start_recording()
                print("Запись активирована.")
            elif key == keyboard.KeyCode.from_char('с'):
                self.__stop_recording()
                return False
            elif key == keyboard.KeyCode.from_char('в'):
                names.set_to_work(False)
                return False
        except AttributeError:
            pass

    def get_class(self):
        global names
        while(names.get_to_work()):
            with sd.InputStream(callback=self.__callback, channels=1, samplerate=self.fs, dtype='int16') as inputStream:
                print("Нажмите:\n\t'з' - заменить искомые объекты\n\t'д' - добавить объект\n\t'в' - выйти.")
                listener = keyboard.Listener(on_press=self.__on_press)
                listener.start()
                listener.join()

class VideoAnalyzer:
    __to_work = True
    def __init__(self, model_name = "yolov8m-worldv2.pt", width = 1280, height = 720):
        self.__model = YOLOWorld(model_name)
        self.__cap = cv2.VideoCapture(0)
        self.__cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.__cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
    def __set_classes(self):
        global names
        changed, classes_names = names.get_names()            
        if(changed):
            start_time = time.time()
            self.__model.model.clip_model = None
            self.__model.set_classes(classes_names.values())
            print(f"Set classes time: {time.time()-start_time}")
        return classes_names
        
    def start(self):
        self.__cap.read()
        global names
        classes_names = self.__set_classes()
        cur_min_fps = None
        cur_max_fps = None
        totat_frames = 0
        print("starting time")
        record_start_time = time.time()
        prev_frame_time = None
        while self.__cap.isOpened() or self.__to_work:
            success, frame = self.__cap.read()

            if success:
                totat_frames+=1
                classes_names = self.__set_classes()
                results = self.__model.track(frame, persist=True, verbose=False, conf = 0.01)
                
                curr_frame_time = time.time()
                if prev_frame_time is not None:
                    fps = 1 / (curr_frame_time - prev_frame_time)
                    cur_max_fps = fps if cur_max_fps is None else max(fps, cur_max_fps)
                    cur_min_fps = fps if cur_min_fps is None else min(fps, cur_min_fps)
                prev_frame_time = time.time()
                
                for result in results:
                    for i in range(len(result)):
                        cur_class = result.boxes.cls[i].item()
                        cur_color = names.colors(cur_class)
                        x1,y1,x2,y2 = result.boxes.xyxy[i].to(torch.int).tolist()
                        frame = cv2.rectangle(frame, (x1,y1), (x2,y2), cur_color, 2)
                        cv2.putText(frame,
                            f"{list(classes_names.keys())[int(cur_class)]}, conf={result.boxes.conf[i]:.2f}",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_COMPLEX, 0.9,cur_color, 2) 
               
                
                # Display the annotated frame
                cv2.imshow("Tracking", frame)
                cv2.waitKey(1)
                if not names.get_to_work():
                    break
            else:
                break
        print(f" fps:\n\taverage: {totat_frames/(time.time()-record_start_time)}\n\t max: {cur_max_fps}\n\t min: {cur_min_fps}")
        self.__cap.release()
        cv2.destroyAllWindows()
    
    def stop(self):
        self.__to_work = False;


recorder = AudioRecorder()
analyzer = VideoAnalyzer()

analyze_thread = threading.Thread(target=analyzer.start)
analyze_thread.start()  
record_thread = threading.Thread(target=recorder.get_class)
record_thread.start()

analyze_thread.join()
record_thread.join() 