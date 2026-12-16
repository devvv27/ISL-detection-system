import pickle
import queue
import threading
import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from collections import Counter
import speech_recognition as sr
from PIL import Image, ImageTk
import string
import matplotlib.pyplot as plt
import keyboard


model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.7, min_tracking_confidence=0.7)

labels_dict = {4: 'Next', 9: 'A', 10: 'B', 11: 'C', 12: 'U',
               13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'W', 18: 'X', 19: 'H', 20: 'O', 21: 'Z', 22: 'I', 23: 'K',
               24: 'J', 25: 'L', 26: 'M', 27: 'N', 28: 'S', 29: 'T', 30: 'P', 31: 'R', 32: 'Q', 33: 'V', 34: 'Y'}


class WordBuilder:
    def __init__(self):
        self.word = ""
        self.prediction_buffer = [] 
        self.buffer_size = 200 
        self.last_appended_letter = None  

    def append_letter(self, letter):
        """Appends the most frequent letter to the word."""
        self.word += letter

    def update(self, predicted_label):
        """Manages appending logic based on predicted label."""
        if predicted_label == 'Next':   
    
            if self.prediction_buffer:
                most_common_letter = Counter(self.prediction_buffer).most_common(1)[0][0]
                if most_common_letter != self.last_appended_letter:
                    self.append_letter(most_common_letter)
                    self.last_appended_letter = most_common_letter
            self.prediction_buffer = [] 
        else:
         
            if len(self.prediction_buffer) >= self.buffer_size:
                self.prediction_buffer.pop(0)
            self.prediction_buffer.append(predicted_label)

    def get_word(self):
        """Returns the formed word."""
        return self.word
    
    def clear(self, update_display_callback):
        """Clears the word builder state and updates the display."""
        self.word = ""
        self.last_letter = None
        self.next_triggered = False
        update_display_callback()

    def add_space(self, update_display_callback):
        """Adds a space to the word and updates the display."""
        self.word += " "
        update_display_callback()


word_builder = WordBuilder()


def preprocess_features(results, W, H):
    data_aux = []
    x_ = []
    y_ = []

    if len(results.multi_hand_landmarks) == 1:
        hand_landmarks = results.multi_hand_landmarks[0]
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_.append(x)
            y_.append(y)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min(x_))
            data_aux.append(y - min(y_))

        data_aux += [0] * 42

    elif len(results.multi_hand_landmarks) == 2:
        for hand_landmarks in results.multi_hand_landmarks:
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                x_.append(x)
                y_.append(y)

            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))

    else:
        data_aux = [0] * 84

    return np.array(data_aux)


def on_hand_sign_to_text():
    global cap
    # Hide the main menu
    for widget in root.winfo_children():
        widget.destroy()
    
 
    root.geometry("1350x800")
    
    
    panel = tk.Label(root)
    panel.place(x=100, y=3, width=480, height=640)

    T = tk.Label(root)
    T.place(x=60, y=5)
    T.config(text="Sign Language To Text Conversion", font=("Courier", 30, "bold"))

    panel3 = tk.Label(root)  
    panel3.place(x=280, y=585)

    T1 = tk.Label(root)
    T1.place(x=10, y=580)
    T1.config(text="Character :", font=("Courier", 30, "bold"))

    panel5 = tk.Label(root)  
    panel5.place(x=260, y=632)

    T3 = tk.Label(root)
    T3.place(x=10, y=632)
    T3.config(text="Sentence :", font=("Courier", 30, "bold"))

    def update_display():
        panel3.config(text="", font=("Courier", 30))
        panel5.config(text=word_builder.get_word(), font=("Courier", 30), wraplength=1025)

    clear_button = tk.Button(root)
    clear_button.place(x=1205, y=630)
    clear_button.config(text="Clear", font=("Courier", 20), wraplength=100, command=lambda: word_builder.clear(update_display), padx=12)

    space_button = tk.Button(root)
    space_button.place(x=1205, y=580)
    space_button.config(text="Space", font=("Courier", 20), wraplength=100, command=lambda: word_builder.add_space(update_display), padx=12)

    back_button = tk.Button(root)
    back_button.place(x=1205, y=680)
    back_button.config(text="Back", font=("Courier", 20), wraplength=100, command=show_main_menu, padx=20)

    
    cap = cv2.VideoCapture(0)

    def video_loop():
        global word_builder

        if cap is None:
            return
        ret, frame = cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

            data_aux = preprocess_features(results, W, H)

            if len(data_aux) == model.n_features_in_:
                x1 = int(min([lm.x for lm in hand_landmarks.landmark]) * W) - 10
                y1 = int(min([lm.y for lm in hand_landmarks.landmark]) * H) - 10

                prediction = model.predict([data_aux])
                predicted_character = labels_dict[int(prediction[0])]

                
                word_builder.update(predicted_character)

                
                panel3.config(text=predicted_character, font=("Courier", 30))
                panel5.config(text=word_builder.get_word(), font=("Courier", 30), wraplength=1025)

        current_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=current_image)
        panel.imgtk = imgtk
        panel.config(image=imgtk)

        root.after(1, video_loop)

    video_loop()


LETTER_DELAY_MS = 900  # how long each letter's sign is shown


def speech_to_hand_sign():
    """Listen on a background thread and show the hand sign for each letter of what was said.

    The microphone loop runs off the Tk thread so the window stays responsive; results are
    handed back through a queue. Typing a word works too (handy without a microphone).
    """
    for widget in root.winfo_children():
        widget.destroy()
    root.geometry("700x640")

    stop_event = threading.Event()
    results = queue.Queue()
    playback = {"id": 0}  # bumping this cancels the sequence that is currently playing

    tk.Label(root, text="Speech to Hand Sign", font=("Helvetica", 20, "bold")).pack(pady=(14, 4))
    status = tk.Label(root, text="Starting microphone...", font=("Helvetica", 12), fg="#555")
    status.pack()
    said = tk.Label(root, text="", font=("Helvetica", 16))
    said.pack(pady=(8, 4))
    sign = tk.Label(root)
    sign.pack(pady=6)
    letter_label = tk.Label(root, text="", font=("Courier", 28, "bold"))
    letter_label.pack()

    typed = tk.Frame(root)
    typed.pack(pady=10)
    entry = tk.Entry(typed, font=("Helvetica", 14), width=22)
    entry.pack(side="left", padx=6)

    def show_word(text):
        word = ''.join(c for c in text.lower() if c in string.ascii_lowercase or c == ' ')
        said.config(text=f'"{text}"')
        playback["id"] += 1
        play_letters(list(word), playback["id"])

    def play_letters(chars, play_id):
        if stop_event.is_set() or play_id != playback["id"]:
            return
        if not chars:
            letter_label.config(text="")
            return
        char, rest = chars[0], chars[1:]
        if char == ' ':
            sign.config(image='')
            sign.imgtk = None
            letter_label.config(text="␣")
        else:
            try:
                img = Image.open(f'letters/{char}.jpg').convert('RGB')
                img.thumbnail((360, 360))
                imgtk = ImageTk.PhotoImage(img)
                sign.imgtk = imgtk
                sign.config(image=imgtk)
            except FileNotFoundError:
                sign.config(image='')
                sign.imgtk = None
            letter_label.config(text=char.upper())
        root.after(LETTER_DELAY_MS, play_letters, rest, play_id)

    tk.Button(typed, text="Show signs", font=("Helvetica", 12),
              command=lambda: entry.get().strip() and show_word(entry.get().strip())).pack(side="left")
    entry.bind("<Return>", lambda e: entry.get().strip() and show_word(entry.get().strip()))

    def go_back():
        stop_event.set()
        show_main_menu()

    tk.Button(root, text="Back", font=("Helvetica", 12), command=go_back, padx=16).pack(pady=6)

    def listen_worker():
        r = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.8)
                while not stop_event.is_set():
                    results.put(("status", "Listening... say a word"))
                    try:
                        audio = r.listen(source, timeout=3, phrase_time_limit=5)
                    except sr.WaitTimeoutError:
                        continue
                    results.put(("status", "Recognising..."))
                    try:
                        results.put(("text", r.recognize_google(audio).strip()))
                    except sr.UnknownValueError:
                        results.put(("status", "Didn't catch that, try again"))
                    except sr.RequestError as e:
                        results.put(("status", f"Speech service unavailable ({e}). You can type instead."))
                        return
        except (OSError, AttributeError) as e:
            results.put(("status", f"No microphone available ({e}). You can type instead."))

    def poll_results():
        if stop_event.is_set():
            return
        try:
            while True:
                kind, value = results.get_nowait()
                if kind == "status":
                    status.config(text=value)
                else:
                    show_word(value)
        except queue.Empty:
            pass
        root.after(100, poll_results)

    threading.Thread(target=listen_worker, daemon=True).start()
    poll_results()


def show_main_menu():
    global cap
    # free the webcam when leaving hand-sign mode so it can be reopened later
    if 'cap' in globals() and cap is not None:
        cap.release()
        cap = None

    for widget in root.winfo_children():
        widget.destroy()

    
    root.geometry("400x300")

    tk.Label(root, text="ISL Translator:", font=("Helvetica", 16)).pack(pady=20)
    tk.Button(root, text="Hand sign to text", command=on_hand_sign_to_text, font=("Helvetica", 14)).pack(pady=10)
    tk.Button(root, text="Speech to hand sign", command=speech_to_hand_sign, font=("Helvetica", 14)).pack(pady=10)


root = tk.Tk()
root.title("Sign Language To Text Conversion")
root.geometry("400x300")

show_main_menu()

root.mainloop()


if globals().get('cap') is not None:
    cap.release()

cv2.destroyAllWindows()
