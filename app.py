from flask import Flask, render_template_string, request
from utils import analyze_image
import os
import base64

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Pixel-X - Image Authenticity Check</title>
<style>
body { font-family: Arial; text-align: center; background-color: #f0f2f5; }
h1 { color: #333; }
form { margin-top: 30px; }
input[type=file] { padding: 10px; }
button { padding: 10px 20px; background: #007bff; color: white; border: none; border-radius: 8px; cursor: pointer; }
.result { margin-top: 30px; font-size: 20px; }
img { margin-top: 20px; max-width: 400px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.2); }
</style>
</head>
<body>
<h1>🧠 Pixel-X: Image Authenticity Detector</h1>
<form action="/" method="post" enctype="multipart/form-data">
    <input type="file" name="image" accept="image/*" required><br><br>
    <button type="submit">Check Authenticity</button>
</form>

{% if uploaded_img %}
    <div class="result">
        <h3>Uploaded Image Preview:</h3>
        <img src="data:image/jpeg;base64,{{ uploaded_img }}" alt="Uploaded Image">
        <h2>Authenticity Score: {{ score }}%</h2>
        <h3>Verdict: {{ result }}</h3>
    </div>
{% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        img = request.files["image"]
        path = "sample.jpg"
        img.save(path)

        # Analyze authenticity
        score, verdict, v, b = analyze_image(path)

        # Convert uploaded image to base64 for display
        with open(path, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode("utf-8")

        return render_template_string(HTML, result=verdict, score=score, uploaded_img=encoded_img)

    return render_template_string(HTML)

if __name__ == "__main__":
    app.run(debug=True)
