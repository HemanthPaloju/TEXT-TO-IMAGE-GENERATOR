from flask import Flask, render_template, request
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch, os
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/generated'

# Model ID
model_id = "CompVis/stable-diffusion-v1-4"

# Force CPU (if GPU is weak)
device = "cpu"
dtype = torch.float32  # float16 breaks on CPU

# Load pipeline
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.enable_attention_slicing()
pipe.safety_checker = None  # optional, disables safety filter

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        prompt = request.form["prompt"]
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])

        # Generate image: use 30 steps on CPU for reasonable quality
        image = pipe(prompt, height=256, width=256, num_inference_steps=30).images[0]
        
        filename = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image.save(filepath)

        return render_template("result.html", image_file=filename, prompt=prompt)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
