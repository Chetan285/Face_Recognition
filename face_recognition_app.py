
import cv2
import face_recognition
import os
import csv
from datetime import datetime
import numpy as np

# Get project directory
base_dir = os.path.dirname(os.path.abspath(__file__))

# Initialize webcam
video_capture = cv2.VideoCapture(0)

# Load known faces
known_faces = []
known_names = []

known_faces_folder = os.path.join(base_dir, "known_faces_folder")

print("Loading known faces...")

for filename in os.listdir(known_faces_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        student_name = os.path.splitext(filename)[0]
        image_path = os.path.join(known_faces_folder, filename)

        student_image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(student_image)

        if len(encodings) > 0:
            known_faces.append(encodings[0])
            known_names.append(student_name)
            print("Loaded:", student_name)
        else:
            print("No face found in:", filename)

print("Total known faces loaded:", len(known_faces))

if len(known_faces) == 0:
    print("WARNING: No known faces loaded. Check your images.")

# Attendance setup
attendance = set()
current_date = datetime.now().strftime("%Y-%m-%d")
attendance_file = os.path.join(base_dir, f"attendance_{current_date}.csv")

if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["Name", "Timestamp"])

# Start face recognition
while True:

    ret, frame = video_capture.read()

    if not ret:
        print("Unable to access camera.")
        break

    # Resize frame
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    # Convert BGR to RGB
    rgb_small_frame = cv2.cvtColor(
        small_frame, cv2.COLOR_BGR2RGB
    )

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(
        rgb_small_frame, face_locations
    )

    face_names = []

    for face_encoding in face_encodings:

        name = "Unknown"

        if known_faces:

            # Calculate face distances
            face_distances = face_recognition.face_distance(
                known_faces, face_encoding
            )

            best_match_index = np.argmin(face_distances)

            # Match if distance is below threshold
            if face_distances[best_match_index] < 0.6:

                name = known_names[best_match_index]

                # Mark attendance only once
                if name not in attendance:

                    attendance.add(name)
                    current_time = datetime.now().strftime("%H:%M:%S")

                    with open(attendance_file, "a", newline="") as csvfile:
                        csv_writer = csv.writer(csvfile)
                        csv_writer.writerow([name, current_time])

                    print("Attendance marked:", name)

        face_names.append(name)

    # Draw face rectangles and names
    for (top, right, bottom, left), name in zip(
        face_locations, face_names
    ):

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(
            frame, (left, top), (right, bottom), (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            name,
            (left + 6, bottom + 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (0, 255, 0),
            1
        )

    cv2.imshow("Face Recognition System", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()

