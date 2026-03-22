import cv2
import os
import numpy as np

# Path to dataset
dataset_path = "dataset"

# Create the recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_dict = {}
current_id = 0

print("🔍 Scanning dataset...")

for filename in os.listdir(dataset_path):
    if filename.endswith(".jpg"):
        path = os.path.join(dataset_path, filename)
        
        # Read image in grayscale
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"⚠️ Skipped {filename} (cannot read image)")
            continue

        # Resize to fixed size (important!)
        img = cv2.resize(img, (200, 200))

        # Extract the label (name before "_")
        name = filename.split("_")[0]

        if name not in label_dict:
            label_dict[name] = current_id
            current_id += 1

        faces.append(img)
        labels.append(label_dict[name])

# Convert lists to numpy arrays
if len(faces) == 0:
    print("❌ No faces found in dataset/. Did you run save_faces.py?")
    exit()

faces = np.array(faces, dtype="uint8")
labels = np.array(labels, dtype="int32")

print(f"✅ Found {len(faces)} face images for training")

# Train the recognizer
recognizer.train(faces, labels)

# Save model
recognizer.save("trainer.yml")

# Save label mappings
with open("labels.txt", "w") as f:
    for name, idx in label_dict.items():
        f.write(f"{idx},{name}\n")

print("🎉 Training complete! Model saved as trainer.yml")
