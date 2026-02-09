import json
import pickle
import re
from http.server import BaseHTTPRequestHandler
from pathlib import Path


# Resolve project root (directory that contains the model files)
BASE_DIR = Path(__file__).resolve().parent.parent


def clean_resume(resume_text: str) -> str:
    """Clean the resume text similarly to the original Flask app."""
    resume_text = re.sub(r"http\S+", " ", resume_text)  # Remove URLs
    resume_text = re.sub(r"RT|cc", " ", resume_text)  # Remove RT and cc
    resume_text = re.sub(r"#\S+", "", resume_text)  # Remove hashtags
    resume_text = re.sub(r"@\S+", " ", resume_text)  # Remove mentions
    resume_text = re.sub(
        r"[%s]" % re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"), " ", resume_text
    )  # Remove punctuations
    resume_text = re.sub(r"[^\x00-\x7f]", r" ", resume_text)  # Remove non-ASCII chars
    resume_text = re.sub(r"\s+", " ", resume_text).strip()  # Remove extra whitespaces
    return resume_text


# Load the model artifacts once per function container
with open(BASE_DIR / "model.pkl", "rb") as f:
    clf = pickle.load(f)

with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
    word_vectorizer = pickle.load(f)

with open(BASE_DIR / "label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


class handler(BaseHTTPRequestHandler):
    """Vercel Python Function entrypoint for POST /api/predict."""

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - required name by BaseHTTPRequestHandler
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""

        try:
            data = json.loads(raw_body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        resume_text = data.get("resume", "")
        if not isinstance(resume_text, str) or not resume_text.strip():
            self._send_json(400, {"error": "Field 'resume' is required"})
            return

        # Clean and vectorize
        cleaned_data = clean_resume(resume_text)
        vectorized_data = word_vectorizer.transform([cleaned_data])

        # Predict and decode
        prediction = clf.predict(vectorized_data)
        category = le.inverse_transform(prediction)[0]

        self._send_json(200, {"category": category})

    def do_GET(self) -> None:  # Optional: simple GET handler for debugging
        self._send_json(200, {"message": "Use POST with JSON {'resume': '...'}"})

