import cv2
import os
import numpy as np
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

# Dataset & model paths
DATASET_PATH = "dataset"
MODEL_PATH = "trainer.yml"
LABELS_PATH = "labels.txt"

if not os.path.exists(DATASET_PATH):
    os.makedirs(DATASET_PATH)

# --- Function 1: Capture face data ---
def capture_faces():
    name = simpledialog.askstring("Input", "Enter person's name:")
    if not name:
        return

    cam = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    count = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{DATASET_PATH}/{name}_{count}.jpg", face)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Capture Faces", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        elif count >= 30:
            break

    cam.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Done", f"Saved {count} images for {name}!")

    # 🔄 Refresh dropdown and train automatically
    refresh_person_list()
    train_model(auto=True)

# --- Function 2: Train recognizer ---
def train_model(auto=False):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_dict = {}
    current_id = 0

    for filename in os.listdir(DATASET_PATH):
        if filename.endswith(".jpg"):
            path = os.path.join(DATASET_PATH, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (200, 200))
            name = filename.split("_")[0]

            if name not in label_dict:
                label_dict[name] = current_id
                current_id += 1

            faces.append(img)
            labels.append(label_dict[name])

    if len(faces) == 0:
        if not auto:
            messagebox.showerror("Error", "No faces found in dataset.")
        return

    faces = np.array(faces, dtype="uint8")
    labels = np.array(labels, dtype="int32")

    recognizer.train(faces, labels)
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "w") as f:
        for name, idx in label_dict.items():
            f.write(f"{idx},{name}\n")

    if not auto:
        messagebox.showinfo("Done", "Training complete! Model saved.")
    else:
        print("✅ Auto-training done after new data.")

# --- Function 3: Recognize faces ---
def recognize_faces():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        messagebox.showerror("Error", "Train the model first!")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    labels = {}
    with open(LABELS_PATH, "r") as f:
        for line in f:
            idx, name = line.strip().split(",")
            labels[int(idx)] = name

    cam = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label_id, confidence = recognizer.predict(face)

            if confidence < 60:
                name = labels[label_id]
                color = (0, 255, 0)
            else:
                name = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

# --- Function 4: Delete a person's data ---
def delete_person():
    selected_name = person_var.get()
    if not selected_name:
        messagebox.showwarning("Select", "Please select a person to delete.")
        return

    deleted = False
    for filename in os.listdir(DATASET_PATH):
        if filename.startswith(selected_name + "_"):
            os.remove(os.path.join(DATASET_PATH, filename))
            deleted = True

    if deleted:
        messagebox.showinfo("Done", f"Deleted all data for {selected_name}. Auto retraining now...")
        refresh_person_list()
        train_model(auto=True)
    else:
        messagebox.showwarning("Not Found", f"No data found for {selected_name}.")

# --- Helper: refresh list of people ---
def refresh_person_list():
    names = set()
    for filename in os.listdir(DATASET_PATH):
        if filename.endswith(".jpg"):
            name = filename.split("_")[0]
            names.add(name)
    person_combo['values'] = sorted(list(names))
    if names:
        person_combo.current(0)
    else:
        person_var.set("")

# --- Tkinter GUI ---
root = tk.Tk()
root.title("Face Recognition Software")

tk.Button(root, text="📸 Input Data", command=capture_faces, width=25, height=2).pack(pady=10)
tk.Button(root, text="👤 Recognize", command=recognize_faces, width=25, height=2).pack(pady=10)

# Dropdown + delete
person_var = tk.StringVar()
person_combo = ttk.Combobox(root, textvariable=person_var, width=22, state="readonly")
person_combo.pack(pady=5)
tk.Button(root, text="🗑 Delete Selected Person", command=delete_person, width=25, height=2, fg="red").pack(pady=10)

refresh_person_list()
root.mainloop()

import pyttsx3

# Initialize speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # speed

def speak(text):
    engine.say(text)
    engine.runAndWait()

def recognize_faces():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        messagebox.showerror("Error", "Train the model first!")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    labels = {}
    with open(LABELS_PATH, "r") as f:
        for line in f:
            idx, name = line.strip().split(",")
            labels[int(idx)] = name

    cam = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    greeted = set()  # avoid repeating greeting too much

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label_id, confidence = recognizer.predict(face)

            if confidence < 60:
                name = labels[label_id]
                color = (0, 255, 0)

                if name not in greeted:  
                    speak(f"Hello {name}, how are you doing today?")
                    greeted.add(name)
            else:
                name = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

