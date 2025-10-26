from tkinter import *
import cv2
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import numpy as np

# Load model dan label
model = load_model('skin_condition_model.h5')
class_names = ['Eczema', 'Rosacea', 'Keratosis', 'Acne', 'Carcinoma', 'Milia']

# Inisialisasi kamera dan window
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Kamera tidak dapat dibuka.")
    exit()

window = Tk()
window.title("Realtime Deteksi Penyakit Kulit")
window.geometry("900x700")

label_video = Label(window)
label_video.pack()

result_label = Label(window, text="Menunggu prediksi...", font=("Arial", 16))
result_label.pack(pady=10)

def realtime_predict():
    ret, frame = cap.read()
    if not ret:
        window.after(30, realtime_predict)
        return

    frame = cv2.flip(frame, 1)
    img = cv2.resize(frame, (224, 224))
    img_normalized = np.expand_dims(img / 255.0, axis=0)

    prediction = model.predict(img_normalized, verbose=0)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    disease_name = class_names[class_idx]

    height, width = frame.shape[:2]
    margin = 50

    if confidence > 60:
        color = (0, 0, 255)
        text_color = (255, 255, 255)
        cv2.rectangle(frame, (margin, margin), (width - margin, height - margin), color, 3)
        cv2.rectangle(frame, (margin, margin), (margin + 400, margin + 100), (0, 0, 0), -1)
        cv2.putText(frame, f"{disease_name}", (margin + 10, margin + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Accuracy: {confidence:.1f}%", (margin + 10, margin + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Tidak terdeteksi jelas", (80, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

    result_label.config(text=f"Hasil: {disease_name} | Confidence: {confidence:.2f}%")

    imgtk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    label_video.imgtk = imgtk
    label_video.configure(image=imgtk)

    window.after(30, realtime_predict)

def on_closing():
    cap.release()
    window.destroy()

window.protocol("WM_DELETE_WINDOW", on_closing)
realtime_predict()
window.mainloop()
