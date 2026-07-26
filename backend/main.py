from flask import Flask, request, jsonify
from flask_cors import CORS
import google.generativeai as genai
import os
import re
import uuid
import logging
from dotenv import load_dotenv

app = Flask(__name__)
CORS(app)

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Configure Gemini API (fail with a clear message instead of a bare KeyError)
API_KEY = os.environ.get('GEMINI_API_KEY')
MODEL_NAME = os.environ.get('MODEL_NAME')
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Create a .env file with GEMINI_API_KEY=your_key "
        "or export it in your environment before starting the server."
    )

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(MODEL_NAME)

# Interview session data structure (in-memory; fine for a demo, not for production/multi-worker)
interview_sessions = {}


def generate_session_id():
    return str(uuid.uuid4())


def generate_interview_questions(job_profile):
    """Ask Gemini for 5 numbered interview questions and parse them robustly."""
    try:
        prompt = f"""Generate 5 technical interview questions for a {job_profile} position.
        Follow these rules:
        1. Focus on role-specific technical skills
        2. Include behavioral questions relevant to the position
        3. Format as a numbered list, one question per line, like:
        1. First question
        2. Second question
        4. Questions should be concise
        5. Avoid markdown formatting (no **, no backticks)"""

        response = model.generate_content(prompt)
        raw_lines = [line.strip() for line in response.text.split('\n') if line.strip()]

        questions = []
        # Match "1. question", "1) question", "1 - question", etc.
        pattern = re.compile(r'^\d+\s*[\.\)\-]\s*(.+)$')
        for line in raw_lines:
            match = pattern.match(line)
            if match:
                questions.append(match.group(1).strip())

        # Fallback: if numbering wasn't matched, just take non-empty lines as-is
        if not questions:
            questions = raw_lines

        if len(questions) < 5:
            logging.warning(
                f"Expected 5 questions, got {len(questions)} for job_profile='{job_profile}'"
            )

        return questions[:5]
    except Exception as e:
        logging.error(f"Error generating questions: {str(e)}")
        return []


def parse_gemini_response(response_text):
    """Extract technical feedback, communication feedback, and score from Gemini's reply."""
    feedback_line = ""
    communication_line = ""
    score = 5  # Default score if parsing fails

    try:
        lines = [line.strip() for line in response_text.split('\n') if line.strip()]
        for line in lines:
            lower = line.lower()
            if lower.startswith('feedback:'):
                feedback_line = line.split(':', 1)[1].strip()
            elif lower.startswith('communication:'):
                communication_line = line.split(':', 1)[1].strip()
            elif lower.startswith('score:'):
                score_str = line.split(':', 1)[1].strip()
                # Pull out the first integer in case Gemini adds extra text (e.g. "7/10")
                digits = re.search(r'\d+', score_str)
                if digits:
                    try:
                        score = min(max(int(digits.group()), 1), 10)
                    except ValueError:
                        score = 5
    except Exception as e:
        logging.error(f"Error parsing response: {str(e)}")

    if not feedback_line:
        feedback_line = "Good effort, but could use more detail."
    if not communication_line:
        communication_line = "Communication was clear."

    return feedback_line, communication_line, score


@app.route('/start_interview', methods=['POST'])
def start_interview():
    try:
        data = request.json or {}
        job_profile = data.get('job_profile', '').strip()

        if not job_profile:
            return jsonify({'error': 'Job profile is required'}), 400

        session_id = generate_session_id()
        questions = generate_interview_questions(job_profile)

        if not questions:
            return jsonify({'error': 'Failed to generate questions'}), 500

        interview_sessions[session_id] = {
            'current_question': 0,
            'questions': questions,
            'scores': [],
            'job_profile': job_profile
        }

        return jsonify({
            'session_id': session_id,
            'question': questions[0],
            'question_number': 1,
            'total_questions': len(questions)
        })

    except Exception as e:
        logging.error(f"Start interview error: {str(e)}")
        return jsonify({'error': 'Server error'}), 500


@app.route('/process_answer', methods=['POST'])
def process_answer():
    try:
        data = request.json or {}
        session_id = data.get('session_id')
        answer = data.get('answer', '').strip()

        if not session_id or session_id not in interview_sessions:
            return jsonify({'error': 'Invalid session'}), 400

        session = interview_sessions[session_id]
        current_index = session['current_question']

        if current_index >= len(session['questions']):
            return jsonify({'error': 'Interview already completed'}), 400

        if not answer:
            return jsonify({'error': 'Answer is required'}), 400

        # Generate feedback and score
        prompt = f"""Analyze this {session['job_profile']} interview answer:
        Question: {session['questions'][current_index]}
        Answer: {answer}

        Provide:
        1. Brief technical feedback (1 sentence)
        2. Communication skills assessment (1 sentence)
        3. Score (1-10)

        Format exactly like this:
        Feedback: [technical feedback]
        Communication: [communication assessment]
        Score: [number]"""

        response = model.generate_content(prompt)
        feedback, communication_feedback, score = parse_gemini_response(response.text)

        # Update session
        session['scores'].append(score)
        session['current_question'] += 1

        # Prepare response
        completed = session['current_question'] >= len(session['questions'])
        avg_score = sum(session['scores']) / len(session['scores']) if session['scores'] else 0

        return jsonify({
            'session_id': session_id,
            'feedback': feedback,
            'communication_feedback': communication_feedback,
            'question_score': score,
            'average_score': round(avg_score, 1),
            'completed': completed,
            'question_number': session['current_question'] + 1 if not completed else None,
            'total_questions': len(session['questions']),
            'next_question': session['questions'][session['current_question']] if not completed else None
        })

    except Exception as e:
        logging.error(f"Process answer error: {str(e)}")
        return jsonify({'error': 'Server error'}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    # debug=True is convenient locally but should be off in production
    app.run(host='0.0.0.0', port=5000, debug=True)
