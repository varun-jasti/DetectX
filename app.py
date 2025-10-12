import argparse
import os
import cv2
import time
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, Response, flash, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Configure upload folders
UPLOAD_FOLDER = 'uploads'
DETECTED_FOLDER = 'static/detected_images'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DETECTED_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'mp4'}

# Global variables for video processing
current_video_path = None
video_pause = False
video_stop = False
current_model_type = 'object_detection'

try:
    # Load all models
    yolo_model = YOLO('yolo11m.pt')  # Detection model
    classifier_model = YOLO('yolo11m-cls.pt')  # Classification model
    segmentation_model = YOLO('yolo11m-seg.pt')  # Segmentation model
    pose_model = YOLO('yolo11m-pose.pt')  # Pose estimation model
except Exception as e:
    print(f"Error loading models: {e}")
    raise

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def home():
    return render_template('index.html')

@app.route('/video_control', methods=['POST'])
def video_control():
    global video_pause, video_stop
    action = request.json.get('action')
    
    if action == 'pause':
        video_pause = not video_pause
        return jsonify({'status': 'paused' if video_pause else 'playing'})
    elif action == 'stop':
        video_stop = True
        video_pause = False
        return jsonify({'status': 'stopped'})
    elif action == 'resume':
        video_stop = False
        video_pause = False
        return jsonify({'status': 'playing'})
        
    return jsonify({'status': 'error'})

@app.route("/", methods=["POST"])
def predict_img():
    global current_video_path, video_stop, video_pause, current_model_type
    
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    if 'model_type' not in request.form:
        flash('No model type selected')
        return redirect(request.url)

    file = request.files['file']
    model_type = request.form['model_type']
    current_model_type = model_type  # Update the global model type

    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)

    if not allowed_file(file.filename):
        flash('Invalid file type. Allowed types are: ' + ', '.join(ALLOWED_EXTENSIONS))
        return redirect(request.url)

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Save original file to static folder for display
        static_filepath = os.path.join('static', 'uploads', filename)
        os.makedirs(os.path.dirname(static_filepath), exist_ok=True)
        with open(filepath, 'rb') as f:
            with open(static_filepath, 'wb') as f2:
                f2.write(f.read())

        file_extension = filename.rsplit('.', 1)[1].lower()

        if model_type == "object_detection":
            if file_extension in ['jpg', 'jpeg', 'png']:
                img = cv2.imread(filepath)
                if img is None:
                    flash('Error reading image file')
                    return redirect(request.url)
                
                results = yolo_model(img)
                result_img = results[0].plot()
                result_img_path = save_detected_image(result_img)
                return render_template('index.html', 
                                    image_path=result_img_path,
                                    original_image='uploads/' + filename)

            elif file_extension == 'mp4':
                current_video_path = filepath
                video_stop = False
                video_pause = False
                return render_template('index.html', 
                                    video_feed=True,
                                    original_video='uploads/' + filename)

        elif model_type == "classification":
            try:
                results = classifier_model(filepath)
                probs = results[0].probs
                top5_indices = probs.top5
                scores = probs.data[top5_indices]
                
                decoded_preds = [(classifier_model.names[idx], float(score)) 
                               for idx, score in zip(top5_indices, scores)]
                
                return render_template('index.html', 
                                    classification_results=decoded_preds,
                                    original_image='uploads/' + filename)
            except Exception as e:
                flash(f'Error during classification: {str(e)}')
                return redirect(request.url)

        elif model_type == "segmentation":
            if file_extension in ['jpg', 'jpeg', 'png']:
                img = cv2.imread(filepath)
                if img is None:
                    flash('Error reading image file')
                    return redirect(request.url)
                
                results = segmentation_model(img)
                result_img = results[0].plot()
                result_img_path = save_detected_image(result_img)
                return render_template('index.html', 
                                    image_path=result_img_path,
                                    original_image='uploads/' + filename)

        elif model_type == "pose_estimation":
            if file_extension in ['jpg', 'jpeg', 'png']:
                img = cv2.imread(filepath)
                if img is None:
                    flash('Error reading image file')
                    return redirect(request.url)
                
                results = pose_model(img)
                result_img = results[0].plot()
                result_img_path = save_detected_image(result_img)
                return render_template('index.html', 
                                    image_path=result_img_path,
                                    original_image='uploads/' + filename)

            elif file_extension == 'mp4':
                current_video_path = filepath
                video_stop = False
                video_pause = False
                return render_template('index.html', 
                                    video_feed=True,
                                    original_video='uploads/' + filename)

    except Exception as e:
        flash(f'Error processing file: {str(e)}')
        return redirect(request.url)

    return redirect(request.url)

def save_detected_image(img):
    try:
        filename = f'detected_{int(time.time())}.jpg'
        file_path = os.path.join(DETECTED_FOLDER, filename)
        cv2.imwrite(file_path, img)
        return 'detected_images/' + filename
    except Exception as e:
        print(f"Error saving detected image: {e}")
        raise

def generate_frames():
    global current_video_path, video_pause, video_stop, current_model_type
    
    if not current_video_path:
        return
    
    cap = cv2.VideoCapture(current_video_path)
    
    while True:
        if video_stop:
            cap.release()
            break
            
        if video_pause:
            time.sleep(0.1)  # Reduce CPU usage while paused
            continue
            
        success, frame = cap.read()
        if not success:
            break
        
        # Use the appropriate model based on current_model_type
        if current_model_type == 'pose_estimation':
            results = pose_model(frame)
        else:
            results = yolo_model(frame)
            
        result_frame = results[0].plot()
        
        # Convert to jpg for streaming
        ret, buffer = cv2.imencode('.jpg', result_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flask app for object detection and classification")
    parser.add_argument("--port", default=5000, type=int, help="port number")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()
    
    app.run(host="0.0.0.0", port=args.port, debug=args.debug)