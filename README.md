# Face Recognition Attendance System

Webcam face-recognition attendance. Runs as a **web page on GitHub Pages** (`index.html`) and as the original **Python / OpenCV desktop script** (`face_recognition_app.py`, `enhanced_2_main.py`).

**Live site:** https://chetan285.github.io/Face_Recognition/

## Web version
- Face detection and recognition run in your browser with [face-api.js](https://github.com/vladmandic/face-api) (TensorFlow.js). Nothing is uploaded.
- Photos in `known_faces_folder/` are loaded automatically; the person's name is the file name.
- You can also upload photos or capture a face from the camera (saved only in your browser).
- Match rule is the same as the Python code: closest known face, distance below 0.6.
- Each person is marked once per day. **Download CSV** gives `attendance_YYYY-MM-DD.csv` with `Name,Timestamp`.

### Adding a person
1. Put `Name.jpg` in `known_faces_folder/`.
2. Add `"Name.jpg"` to `known_faces_folder/faces.json` (a static site cannot list a folder, so this file is the list).
3. Commit and push.

## Deploy on GitHub Pages
1. Push these files to the repo root (`main` branch).
2. Settings → Pages → Source: *Deploy from a branch* → `main` / `/ (root)` → Save.
3. Open the URL above after about a minute. The camera needs HTTPS, which Pages provides.

## Run locally
```
python3 -m http.server 8000
```
Open http://localhost:8000 (opening `index.html` directly with `file://` will not load the photos or camera).

## Python version
```
pip install opencv-python face_recognition numpy
python face_recognition_app.py
```
Press `q` to quit.

## Privacy
`known_faces_folder/` is public once pushed. Only include photos of people who agree to it.
