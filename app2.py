from flask import Flask, render_template, request
from diffusers import StableDiffusionPipeline
import torch, os
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/generated'

# Load model
model_id = "CompVis/stable-diffusion-v1-4"

# Automatically switch between GPU and CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
pipe = pipe.to(device)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        prompt = request.form["prompt"]
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])

        # Generate smaller image for low memory
        image = pipe(prompt, height=256, width=256).images[0]
        
        filename = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image.save(filepath)

        return render_template("result.html", image_file=filename, prompt=prompt)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
