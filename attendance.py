import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import os
import json
from datetime import datetime

# Initialize face analysis
app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# JSON file to store face embeddings
DATABASE_FILE = "pic.json"
ATTENDANCE_FILE = "attendance_new.csv"

# ---------------- JSON DATABASE FUNCTIONS ---------------- #

def load_database():
    """Load face embeddings from JSON file."""
    if not os.path.exists(DATABASE_FILE):
        return {"users": []}

    try:
        with open(DATABASE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"users": []}


def save_database(database):
    """Save face embeddings to JSON file."""
    with open(DATABASE_FILE, "w") as f:
        json.dump(database, f, indent=4)


def cosine_similarity(a, b):
    """Compute cosine similarity between two embeddings."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------------- ATTENDANCE ---------------- #

def mark_attendance(name):
    """Marks attendance in CSV if not already marked."""
    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d %H:%M:%S")

    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            for line in f.readlines():
                if line.startswith(name + ","):
                    return

    with open(ATTENDANCE_FILE, "a") as f:
        f.write(f"{name},{dt_string}\n")


# ---------------- FACE RECOGNITION ---------------- #

def recognize_face(face_embedding):
    """Recognize face using embeddings stored in JSON."""
    db = load_database()

    best_name = None
    best_score = -1

    for user in db["users"]:

        stored_embedding = np.asarray(
            user["embedding"],
            dtype=np.float32
        )

        score = cosine_similarity(
            face_embedding,
            stored_embedding
        )

        if score > best_score:
            best_score = score
            best_name = user["name"]

    THRESHOLD = 0.6

    if best_score >= THRESHOLD:
        return best_name

    return None


# ---------------- ENROLL FACE ---------------- #
    """Store new face embedding in JSON."""

    db = load_database()

    # Prevent duplicate names
    for user in db["users"]:
        if user["name"].lower() == name.lower():
            print(f"{name} already exists.")
            return

    db["users"].append(
        {
            "name": name,
            "embedding": face_embedding.tolist()
        }
    )

    save_database(db)

    print(f"Face enrolled successfully for {name}")


# ---------------- CAMERA ---------------- #

cap = cv2.VideoCapture(0)

print("Press 'e' to enroll a new face, 'q' to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    faces = app.get(frame)

    for face in faces:

        bbox = face.bbox.astype(int)

        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        name = recognize_face(face.normed_embedding)

        if name:

            cv2.putText(
                frame,
                name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            mark_attendance(name)

        else:

            cv2.putText(
                frame,
                "Unknown",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    cv2.imshow("Face Attendance", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('e'):

        if len(faces) == 0:
            print("No face detected.")
            continue

        if len(faces) > 1:
            print("Multiple faces detected. Please show only one face.")
            continue

        name = input("Enter name: ").strip()

        if name:
            enroll_face(
                faces[0].normed_embedding,
                name
            )

cap.release()
cv2.destroyAllWindows()