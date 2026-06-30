from flask import Flask, render_template, request
from utils import analyze_image, get_detailed_report
import os
import base64

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # Check if file was uploaded
        if 'image' not in request.files:
            return render_template("index.html", error="No file uploaded.")

        img_file = request.files["image"]

        if img_file.filename == '':
            return render_template("index.html", error="No file selected.")

        if not allowed_file(img_file.filename):
            return render_template("index.html", error="Invalid file type. Please upload an image.")

        # Save the uploaded file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_upload.jpg')
        img_file.save(filepath)

        # Analyze the image
        score, verdict, variance, brightness = analyze_image(filepath)

        # Get detailed per-method scores
        detailed_scores = get_detailed_report(filepath)

        # Convert uploaded image to base64 for display
        with open(filepath, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode("utf-8")

        # Clean up temp file
        try:
            os.remove(filepath)
        except OSError:
            pass

        return render_template(
            "index.html",
            result=verdict,
            score=score,
            uploaded_img=encoded_img,
            variance=variance,
            brightness=brightness,
            detailed_scores=detailed_scores
        )

    return render_template("index.html")


@app.errorhandler(413)
def file_too_large(e):
    return render_template("index.html", error="File too large. Maximum size is 16MB."), 413


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
