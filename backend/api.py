from flask import Flask, request, jsonify
from flask_cors import CORS
from backend.meeting_pipeline import process_meeting_transcript
from backend.unified_query import unified_query
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables to store processed data
processed_data = {
    "summary": None,
    "actions": None,
    "vectorstore_created": False
}

@app.route('/process_meeting', methods=['POST'])
def process_meeting():
    data = request.json
    source = data.get('source', 'text')  # 'text' or 'file'
    input_data = data.get('input', '')

    if not input_data:
        return jsonify({"error": "No input provided"}), 400

    try:
        if source == 'file':
            # input_data is file path
            summary, actions = process_meeting_transcript(input_data, is_audio=False, is_text=False)
        else:
            # source == 'text', input_data is text content
            summary, actions = process_meeting_transcript(input_data, is_audio=False, is_text=True)

        processed_data["summary"] = summary
        processed_data["actions"] = actions
        processed_data["vectorstore_created"] = True
        return jsonify({
            "summary": summary,
            "actions": actions,
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/ask_question', methods=['POST'])
def ask_question():
    if not processed_data["vectorstore_created"]:
        return jsonify({"error": "No meeting processed yet"}), 400

    data = request.json
    question = data.get('question', '')
    source = data.get('source', 'both')  # meetings, papers, or both

    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        answer = unified_query(question, source=source)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_summary', methods=['GET'])
def get_summary():
    if processed_data["summary"]:
        return jsonify({"summary": processed_data["summary"]})
    else:
        return jsonify({"error": "No summary available"}), 404

@app.route('/list_meetings', methods=['GET'])
def list_meetings():
    try:
        import os
        data_dir = "data"
        if not os.path.exists(data_dir):
            return jsonify({"meetings": []})
        files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
        return jsonify({"meetings": files})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/list_papers', methods=['GET'])
def list_papers():
    try:
        import os
        data_dir = "data"
        if not os.path.exists(data_dir):
            return jsonify({"papers": []})
        files = [f for f in os.listdir(data_dir) if f.endswith('.pdf')]
        return jsonify({"papers": files})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Run without debugger/reloader/watchdog to avoid Windows socket/thread issues.
    # In production use a proper WSGI server (gunicorn/uvicorn/etc.).
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)