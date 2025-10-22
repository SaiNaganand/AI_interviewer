from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime

app = Flask(__name__)
app.secret_key = "secure_secret_key"

# Initialize MediaPipe face detector
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# Candidate data and question set
candidate_data = {}

questions = [
    {"question": "Which data structure uses LIFO order?",
     "options": ["Queue", "Stack", "Array", "Tree"], "answer": "Stack"},
    {"question": "Which sorting algorithm is the fastest on average?",
     "options": ["Bubble Sort", "Quick Sort", "Insertion Sort", "Selection Sort"], "answer": "Quick Sort"},
    {"question": "What does CPU stand for?",
     "options": ["Central Process Unit", "Central Processing Unit", "Computer Personal Unit", "Control Processing Unit"], "answer": "Central Processing Unit"},
    {"question": "Which layer of OSI model does IP belong to?",
     "options": ["Transport", "Network", "Application", "Data Link"], "answer": "Network"},
    {"question": "Which data type is immutable in Python?",
     "options": ["List", "Dictionary", "Tuple", "Set"], "answer": "Tuple"},
    {"question": "Which of these is a supervised learning algorithm?",
     "options": ["K-Means", "Linear Regression", "PCA", "Apriori"], "answer": "Linear Regression"},
    {"question": "Which database language is used for queries?",
     "options": ["HTML", "SQL", "XML", "NoSQL"], "answer": "SQL"},
    {"question": "Which keyword is used to create a function in Python?",
     "options": ["define", "function", "def", "lambda"], "answer": "def"},
    {"question": "Which of these is a NoSQL database?",
     "options": ["PostgreSQL", "MongoDB", "MySQL", "Oracle"], "answer": "MongoDB"},
    {"question": "What does GATE stand for?",
     "options": ["Graduate Aptitude Test in Engineering", "General Aptitude Test in Engineering", "Graduate Aptitude Technical Exam", "Graduate Advanced Test in Engineering"],
     "answer": "Graduate Aptitude Test in Engineering"},
    {"question": "Which protocol is used for email transmission?",
     "options": ["HTTP", "SMTP", "FTP", "SSH"], "answer": "SMTP"},
    {"question": "Which programming paradigm does Python support?",
     "options": ["Object-Oriented", "Functional", "Procedural", "All of these"], "answer": "All of these"},
    {"question": "Which one is a Python framework for web apps?",
     "options": ["React", "Flask", "Vue", "Angular"], "answer": "Flask"},
    {"question": "Which type of learning uses rewards and penalties?",
     "options": ["Supervised", "Unsupervised", "Reinforcement", "Transfer"], "answer": "Reinforcement"},
    {"question": "Which is a version control system?",
     "options": ["Git", "Docker", "Kubernetes", "TensorFlow"], "answer": "Git"},
    {"question": "Which algorithm is used in Dijkstra’s shortest path?",
     "options": ["Greedy", "Divide and Conquer", "Dynamic Programming", "Backtracking"], "answer": "Greedy"},
    {"question": "Which layer of OSI model handles encryption?",
     "options": ["Presentation", "Session", "Transport", "Application"], "answer": "Presentation"},
    {"question": "Which command creates a virtual environment in Python 3?",
     "options": ["pyenv create", "python -m venv env", "pip install venv", "virtualenv3"], "answer": "python -m venv env"},
    {"question": "Which metric is used to evaluate classification accuracy?",
     "options": ["MSE", "Precision", "Recall", "All of these"], "answer": "All of these"},
    {"question": "Which is not an operating system?",
     "options": ["Windows", "Linux", "Oracle", "macOS"], "answer": "Oracle"}
]


@app.route('/')
def home():
    return render_template('login.html')


@app.route('/start', methods=['POST'])
def start():
    name = request.form['name']
    cid = request.form['candidate_id']
    session['candidate'] = {"name": name, "id": cid}
    candidate_data[cid] = {"name": name, "score": 0, "malpractice": 0, "start_time": datetime.now()}
    return redirect(url_for('interview'))


@app.route('/interview')
def interview():
    if 'candidate' not in session:
        return redirect('/')
    return render_template('interview.html', total=len(questions))


@app.route('/get_question/<int:index>')
def get_question(index):
    if index < len(questions):
        return jsonify(questions[index])
    return jsonify({"done": True})


@app.route('/submit_answer', methods=['POST'])
def submit_answer():
    data = request.json
    cid = session['candidate']['id']
    q_idx = data['index']
    answer = data['answer']
    if questions[q_idx]['answer'] == answer:
        candidate_data[cid]["score"] += 1
    return jsonify({"ok": True})


@app.route('/upload_frame', methods=['POST'])
def upload_frame():
    file = request.files['frame']
    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_mp = face_detector.process(rgb_frame)

    warning = None
    cid = session['candidate']['id']

    if results_mp.detections and len(results_mp.detections) > 0:
        if len(results_mp.detections) > 1:
            warning = "⚠️ Multiple faces detected!"
            candidate_data[cid]["malpractice"] += 1
    else:
        warning = "⚠️ No face detected!"
        candidate_data[cid]["malpractice"] += 1

    return jsonify({"warning": warning})


@app.route('/finish', methods=['POST'])
def finish():
    cid = session['candidate']['id']
    result = candidate_data[cid]
    result["end_time"] = datetime.now()
    duration = result["end_time"] - result["start_time"]
    result["duration"] = str(duration).split('.')[0]  # hh:mm:ss
    return jsonify({
        "name": result["name"],
        "score": result["score"],
        "malpractice": result["malpractice"],
        "duration": result["duration"]
    })


if __name__ == "__main__":
    app.run(debug=True)