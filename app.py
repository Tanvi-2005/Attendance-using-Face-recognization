from flask import Flask, render_template, request, jsonify
import json
import os
import base64
import numpy as np
import cv2
from datetime import datetime

app = Flask(__name__)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
STUDENTS_FILE = os.path.join(DATA_DIR, 'students.json')
ATTENDANCE_FILE = os.path.join(DATA_DIR, 'attendance.json')
FACE_DATA_FILE = os.path.join(DATA_DIR, 'face_data.json')

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def load_students():
    """Load students data from JSON file."""
    with open(STUDENTS_FILE, 'r') as f:
        return json.load(f)


def load_attendance():
    """Load attendance data from JSON file."""
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_attendance(data):
    """Save attendance data to JSON file."""
    with open(ATTENDANCE_FILE, 'w') as f:
        json.dump(data, f, indent=4)


def load_face_data():
    """Load face data from JSON file."""
    if os.path.exists(FACE_DATA_FILE):
        with open(FACE_DATA_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_face_data(data):
    """Save face data to JSON file."""
    with open(FACE_DATA_FILE, 'w') as f:
        json.dump(data, f, indent=4)


def detect_face(image_array):
    """Detect face in image using Haar Cascade."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return len(faces) > 0, faces


def extract_face_encoding(image_array):
    """Extract face encoding (simple histogram-based)."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    # Resize to fixed size
    resized = cv2.resize(gray, (100, 100))
    # Return flattened array as simple encoding
    return resized.flatten().tolist()


@app.route('/')
def index():
    """Render the main dashboard."""
    students = load_students()
    face_data = load_face_data()
    return render_template('index.html', students=students, registered_faces=len(face_data))


@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    """Get attendance for a specific date."""
    date = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))
    attendance = load_attendance()
    return jsonify(attendance.get(date, {}))


@app.route('/api/attendance', methods=['POST'])
def save_daily_attendance():
    """Save attendance for a specific date."""
    data = request.get_json()
    date = data.get('date')
    attendance_records = data.get('attendance', {})
    
    attendance = load_attendance()
    attendance[date] = attendance_records
    save_attendance(attendance)
    
    return jsonify({'success': True, 'message': 'Attendance saved successfully!'})


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get attendance statistics."""
    date = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))
    attendance = load_attendance()
    students = load_students()
    
    date_attendance = attendance.get(date, {})
    total_students = len(students)
    
    present_count = sum(1 for status in date_attendance.values() if status == 'present')
    absent_count = sum(1 for status in date_attendance.values() if status == 'absent')
    late_count = sum(1 for status in date_attendance.values() if status == 'late')
    
    return jsonify({
        'total_students': total_students,
        'present': present_count,
        'absent': absent_count,
        'late': late_count
    })


# Face Recognition Endpoints using OpenCV

@app.route('/api/face/register', methods=['POST'])
def register_face():
    """Register a new face with student details."""
    data = request.get_json()
    student_name = data.get('name')
    roll_number = data.get('roll_number')
    image_data = data.get('image')
    
    if not student_name or not roll_number or not image_data:
        return jsonify({'success': False, 'message': 'Missing required fields'})
    
    try:
        # Decode base64 image
        image_data_clean = image_data.split(',')[1] if ',' in image_data else image_data
        image_bytes = base64.b64decode(image_data_clean)
        
        # Save temporary image file
        temp_path = os.path.join(DATA_DIR, 'temp_face.jpg')
        with open(temp_path, 'wb') as f:
            f.write(image_bytes)
        
        # Load image with OpenCV
        image = cv2.imread(temp_path)
        
        # Remove temp file
        os.remove(temp_path)
        
        if image is None:
            return jsonify({'success': False, 'message': 'Could not load image'})
        
        # Detect face
        has_face, faces = detect_face(image)
        
        if not has_face:
            return jsonify({'success': False, 'message': 'No face detected. Please position your face in front of the camera.'})
        
        if len(faces) > 1:
            return jsonify({'success': False, 'message': 'Multiple faces detected. Please use photo with only one face.'})
        
        # Extract face encoding
        face_encoding = extract_face_encoding(image)
        
        # Load existing face data
        face_data = load_face_data()
        
        # Check if roll number already registered
        for key, value in face_data.items():
            if value.get('roll_number') == roll_number:
                return jsonify({'success': False, 'message': f'Student with roll number {roll_number} is already registered'})
        
        # Store face data
        student_id = str(len(face_data) + 1)
        face_data[student_id] = {
            'name': student_name,
            'roll_number': roll_number,
            'encoding': face_encoding,
            'registered_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        save_face_data(face_data)
        
        return jsonify({
            'success': True, 
            'message': f'Successfully registered {student_name}!',
            'student_id': student_id
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})


@app.route('/api/face/identify', methods=['POST'])
def identify_face():
    """Identify a face and mark attendance automatically."""
    data = request.get_json()
    image_data = data.get('image')
    date = data.get('date', datetime.now().strftime('%Y-%m-%d'))
    
    if not image_data:
        return jsonify({'success': False, 'message': 'No image provided'})
    
    try:
        # Decode base64 image
        image_data_clean = image_data.split(',')[1] if ',' in image_data else image_data
        image_bytes = base64.b64decode(image_data_clean)
        
        # Save temporary image file
        temp_path = os.path.join(DATA_DIR, 'temp_identify.jpg')
        with open(temp_path, 'wb') as f:
            f.write(image_bytes)
        
        # Load image with OpenCV
        image = cv2.imread(temp_path)
        
        # Remove temp file
        os.remove(temp_path)
        
        if image is None:
            return jsonify({'success': False, 'message': 'Could not load image', 'identified': False})
        
        # Detect face
        has_face, faces = detect_face(image)
        
        if not has_face:
            return jsonify({'success': False, 'message': 'No face detected', 'identified': False})
        
        # Extract face encoding
        unknown_encoding = extract_face_encoding(image)
        
        # Load face data
        face_data = load_face_data()
        
        if len(face_data) == 0:
            return jsonify({'success': False, 'message': 'No registered faces found. Please register students first.', 'identified': False})
        
        # Compare with known faces using simple Euclidean distance
        best_match = None
        best_distance = float('inf')
        
        for student_id, student_data in face_data.items():
            stored_encoding = np.array(student_data['encoding'])
            unknown = np.array(unknown_encoding)
            
            # Calculate Euclidean distance
            distance = np.sqrt(np.sum((stored_encoding - unknown) ** 2))
            
            # Threshold for match (adjust as needed)
            if distance < best_distance and distance < 5000:
                best_distance = distance
                best_match = student_id
        
        if best_match:
            student_data = face_data[best_match]
            
            # Mark attendance
            attendance = load_attendance()
            if date not in attendance:
                attendance[date] = {}
            
            attendance[date][best_match] = 'present'
            save_attendance(attendance)
            
            return jsonify({
                'success': True,
                'message': f'Attendance marked for {student_data["name"]}',
                'identified': True,
                'student': {
                    'id': best_match,
                    'name': student_data['name'],
                    'roll_number': student_data['roll_number']
                }
            })
        
        return jsonify({
            'success': False, 
            'message': 'Face not recognized. Please register first.',
            'identified': False
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}', 'identified': False})


@app.route('/api/face/registered', methods=['GET'])
def get_registered_faces():
    """Get list of registered faces."""
    face_data = load_face_data()
    
    registered = []
    for student_id, data in face_data.items():
        registered.append({
            'id': student_id,
            'name': data['name'],
            'roll_number': data['roll_number'],
            'registered_at': data['registered_at']
        })
    
    return jsonify({
        'total': len(registered),
        'students': registered
    })


@app.route('/api/face/status', methods=['GET'])
def face_status():
    """Check face recognition availability and status."""
    face_data = load_face_data()
    return jsonify({
        'available': True,
        'registered_count': len(face_data)
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
