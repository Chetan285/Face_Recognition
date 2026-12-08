import cv2
import face_recognition
import os
import csv
from datetime import datetime
import numpy as np

# Initialize video capture
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    print("Error: Could not access the camera.")
    exit()

# Load known faces and names
known_faces = []
known_names = []

known_faces_folder = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "known_faces_folder"
)

if os.path.exists(known_faces_folder):
    for filename in os.listdir(known_faces_folder):
        if filename.endswith(".jpeg"):
            student_name = os.path.splitext(filename)[0]
            student_image = face_recognition.load_image_file(os.path.join(known_faces_folder, filename))
            student_face_encoding = face_recognition.face_encodings(student_image)
            if len(student_face_encoding) > 0:
                known_faces.append(student_face_encoding[0])
                known_names.append(student_name)
else:
    print(f"Error: Known faces folder '{known_faces_folder}' not found.")
    exit()

# Initialize attendance tracking
attendance = set()
current_date = datetime.now().strftime("%Y-%m-%d")
attendance_file = f"attendance_{current_date}.csv"

# Create or append to attendance file
if not os.path.exists(attendance_file):
    with open(attendance_file, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["Name", "Timestamp"])

def draw_stylish_rectangle_with_text(frame, top, right, bottom, left, name):
    """
    Draws a stylish rectangle and text around the detected face.
    """
    # Define rectangle parameters
    rectangle_color = (0, 255, 127)  # A modern greenish color
    text_color = (255, 255, 255)  # White for text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 1

    # Dynamically adjust text position
    text_size = cv2.getTextSize(name, font, font_scale, font_thickness)[0]
    text_x = left
    text_y = top - 10 if top > 20 else bottom + text_size[1] + 10

    # Draw rounded rectangle
    cv2.rectangle(frame, (left, top), (right, bottom), rectangle_color, thickness=2, lineType=cv2.LINE_AA)

    # Draw text background rectangle
    background_rect_start = (text_x - 5, text_y - text_size[1] - 5)
    background_rect_end = (text_x + text_size[0] + 5, text_y + 5)
    cv2.rectangle(frame, background_rect_start, background_rect_end, rectangle_color, thickness=-1)

    # Draw text on top of the background
    cv2.putText(frame, name, (text_x, text_y), font, font_scale, text_color, font_thickness, lineType=cv2.LINE_AA)

while True:
    # Capture frame
    ret, frame = video_capture.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces and compute encodings
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        # Match face to known faces
        matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=0.6)
        face_distances = face_recognition.face_distance(known_faces, face_encoding)
        name = "Unknown"

        if True in matches:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]

        # If a known face is detected, mark attendance
        if name != "Unknown" and name not in attendance:
            attendance.add(name)
            current_time = datetime.now().strftime("%H:%M:%S")
            with open(attendance_file, 'a', newline='') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow([name, current_time])

        # Draw stylish rectangle and label if a name is recognized
        top, right, bottom, left = face_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        draw_stylish_rectangle_with_text(frame, top, right, bottom, left, name)

    # Display the live frame
    cv2.imshow("Attendance System", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release video capture and close windows
video_capture.release()
cv2.destroyAllWindows()
