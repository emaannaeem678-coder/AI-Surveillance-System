import cv2
from ultralytics import YOLO
import pyttsx3
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from datetime import datetime
import os
import time

# yeh voice ka function hay
engine = pyttsx3.init()
engine.setProperty("rate", 150)

def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except:
        pass

# yeh file handling not database 
if not os.path.exists("snapshots"):
    os.makedirs("snapshots")

LOG_FILE = "logs.txt"

def save_log(event):
    with open(LOG_FILE, "a") as file:
        file.write(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {event}\n"
        )

# main class
class SurveillanceSystem:

    def __init__(self, root):

        self.root = root
        self.root.title("AI Surveillance System")
        self.root.geometry("900x700")

        self.running = False
        self.event_count = 0

        try:
            self.model = YOLO("yolov8n.pt")
        except Exception as e:
            messagebox.showerror(
                "YOLO Error",
                f"Could not load yolov8n.pt\n\n{e}"
            )
            root.destroy()
            return

        # Title
        title = tk.Label(
            root,
            text="AI Surveillance System",
            font=("Arial", 20, "bold")
        )
        title.pack(pady=10)

        # Video Area
        self.video_label = tk.Label(root)
        self.video_label.pack()

        # Status
        self.status_label = tk.Label(
            root,
            text="Status: Idle",
            font=("Arial", 12)
        )
        self.status_label.pack(pady=5)

        # Objects
        self.object_label = tk.Label(
            root,
            text="Objects: None",
            font=("Arial", 12)
        )
        self.object_label.pack()

        # Counter
        self.count_label = tk.Label(
            root,
            text="Events Logged: 0",
            font=("Arial", 12)
        )
        self.count_label.pack()

        # Buttons
        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        start_btn = tk.Button(
            button_frame,
            text="Start Camera",
            command=self.start_camera,
            bg="green",
            fg="white",
            width=15
        )
        start_btn.grid(row=0, column=0, padx=10)

        stop_btn = tk.Button(
            button_frame,
            text="Stop Camera",
            command=self.stop_camera,
            bg="red",
            fg="white",
            width=15
        )
        stop_btn.grid(row=0, column=1, padx=10)

    # ---------------- START CAMERA ----------------
    def start_camera(self):

        if self.running:
            return

        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            messagebox.showerror(
                "Camera Error",
                "Could not open camera."
            )
            return

        ret1, self.frame1 = self.cap.read()
        ret2, self.frame2 = self.cap.read()

        if not ret1 or not ret2:
            messagebox.showerror(
                "Camera Error",
                "Could not read camera frames."
            )
            return

        self.previous_objects = set()
        self.running = True

        self.update_frame()

    # ---------------- STOP CAMERA ----------------
    def stop_camera(self):

        self.running = False

        if hasattr(self, "cap"):
            self.cap.release()

        self.video_label.configure(image="")

        self.status_label.config(
            text="Status: Stopped"
        )

   # loop hay yeh ismay changes NAHI KARNY ISKO MAT TANG KRNA
    def update_frame(self):

        if not self.running:
            return

        # Motion Detection
        diff = cv2.absdiff(
            self.frame1,
            self.frame2
        )

        gray = cv2.cvtColor(
            diff,
            cv2.COLOR_BGR2GRAY
        )

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(
            blur,
            25,
            255,
            cv2.THRESH_BINARY
        )

        dilated = cv2.dilate(
            thresh,
            None,
            iterations=3
        )

        contours, _ = cv2.findContours(
            dilated,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False

        for contour in contours:

            if cv2.contourArea(contour) > 1500:
                motion_detected = True
                break

        current_objects = set()

        # Object Detection
        if motion_detected:

            self.status_label.config(
                text="Status: Motion Detected"
            )

            try:
                results = self.model(self.frame1)

                for r in results:

                    for box in r.boxes:

                        confidence = float(
                            box.conf[0]
                        )

                        if confidence < 0.50:
                            continue

                        cls = int(box.cls[0])
                        label = self.model.names[cls]

                        # Only detect persons
                        if label == "person":

                            current_objects.add(label)

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0]
                            )

                            cv2.rectangle(
                                self.frame1,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2
                            )

                            cv2.putText(
                                self.frame1,
                                label,
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 0),
                                2
                            )

            except:
                pass

        else:
            self.status_label.config(
                text="Status: Monitoring"
            )

        # New Detection
        new_objects = current_objects - self.previous_objects

        for obj in new_objects:

            self.event_count += 1

            event_text = f"{obj} detected"

            save_log(event_text)

            filename = (
                f"snapshots/"
                f"{int(time.time())}.jpg"
            )

            cv2.imwrite(
                filename,
                self.frame1
            )

            self.count_label.config(
                text=f"Events Logged: {self.event_count}"
            )

            speak(f"Warning. {obj} detected")

        self.previous_objects = current_objects

        # GUI Labels
        if current_objects:
            self.object_label.config(
                text="Objects: " +
                ", ".join(current_objects)
            )
        else:
            self.object_label.config(
                text="Objects: None"
            )

        # Show Video
        rgb = cv2.cvtColor(
            self.frame1,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)
        image = image.resize((800, 500))

        photo = ImageTk.PhotoImage(image)

        self.video_label.imgtk = photo
        self.video_label.configure(
            image=photo
        )

        # Shift Frames
        self.frame1 = self.frame2

        ret, self.frame2 = self.cap.read()

        if not ret:
            self.stop_camera()
            return

        self.root.after(
            30,
            self.update_frame
        )

# main fucntion
root = tk.Tk()

app = SurveillanceSystem(root)

root.mainloop()