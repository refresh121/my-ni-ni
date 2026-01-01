import os
import cv2
import numpy as np
import zipfile
import urllib.request
from flask import Flask, render_template, request, url_for, send_file
from werkzeug.utils import secure_filename
from collections import Counter
from ultralytics import YOLO

app = Flask(__name__)

# لینک مستقیم دراپ‌باکس شما
MODEL_URL = "https://www.dropbox.com/scl/fi/z94m2vd8gtef5l4if6uv1/1.pt?rlkey=tdmcs16crqttei7kikaq7dpp2&st=cdbwrcio&dl=1"
MODEL_PATH = "1.pt"

# دانلود خودکار مدل اگر در سرور موجود نباشد
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = YOLO(MODEL_PATH)

def get_dominant_color(roi):
    try:
        pixels = roi.reshape(-1, 3)
        pixels = pixels[np.mean(pixels, axis=1) > 60]
        if len(pixels) == 0: return (255, 255, 255)
        colors = [tuple(map(int, p)) for p in pixels]
        most_common = Counter(colors).most_common(1)[0][0]
        return (int(most_common[0]), int(most_common[1]), int(most_common[2]))
    except: return (255, 255, 255)

def process_image(input_path, output_filename):
    img = cv2.imread(input_path)
    if img is None: return
    results = model(img, conf=0.2)
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            roi = img[y1:y2, x1:x2]
            if roi.size == 0: continue
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray_roi, 200, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                main_cnt = max(contours, key=cv2.contourArea)
                dom_color = get_dominant_color(roi)
                mask = np.zeros(gray_roi.shape, np.uint8)
                cv2.drawContours(mask, [main_cnt], -1, 255, -1)
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.erode(mask, kernel, iterations=1)
                roi[mask == 255] = dom_color
                img[y1:y2, x1:x2] = roi
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
    cv2.imwrite(output_path, img)

@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    if request.method == 'POST':
        files = request.files.getlist('files')
        for file in files:
            if file and file.filename:
                filename = secure_filename(file.filename)
                path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(path)
                out_name = "clean_" + filename
                process_image(path, out_name)
                results.append(out_name)
    return render_template('index.html', results=results)

@app.route('/download_all')
def download_all():
    zip_path = os.path.join(BASE_DIR, 'processed_images.zip')
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for root, dirs, files in os.walk(app.config['UPLOAD_FOLDER']):
            for file in files:
                if file.startswith('clean_'):
                    zipf.write(os.path.join(root, file), file)
    return send_file(zip_path, as_attachment=True)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))

    app.run(host='0.0.0.0', port=port)
