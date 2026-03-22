import cv2
import os

# Create dataset folder if not exists
dataset_path = "dataset"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Start webcam
cam = cv2.VideoCapture(0)
cv2.namedWindow("Capture Faces")

user_name = input("Enter person's name: ").strip()

count = 0
while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face = gray[y:y+h, x:x+w]

        # Save image with person's name
        cv2.imwrite(f"dataset/{user_name}_{count}.jpg", face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Capture Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    elif count >= 30:  # Collect 30 samples per person
        break

cam.release()
cv2.destroyAllWindows()

print(f"✅ Saved {count} images for {user_name} in dataset/")
