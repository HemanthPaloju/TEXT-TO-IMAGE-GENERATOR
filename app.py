from flask import Flask, render_template, request, redirect, url_for, session
#import cv2
import numpy as np
import torch
import os

app = Flask(__name__)
# Set a secret key for session management (MUST be set for sessions to work)
app.secret_key = 'your_strong_and_unique_secret_key_12345' 

# --- Simple Authentication Credentials ---
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin"


model_ids = "CompVis/stable-diffusion-v1-4"


@app.route("/login", methods=["GET", "POST"])
def login():
    """Handles user login."""
    # If the user is already logged in, redirect to the main page
    if session.get('logged_in'):
        return redirect(url_for('index'))

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            # Login successful: set session flag
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            # Login failed: pass error message to the template
            error = "Invalid Credentials. Use 'admin' / 'admin'."
            return render_template("login.html", error=error)

    # Display the login form
    return render_template("login.html")

@app.route("/logout")
def logout():
    """Logs the user out by clearing the session flag."""
    session.pop('logged_in', None)
    return redirect(url_for('login'))

@app.route("/", methods=["GET", "POST"])
def index():
    """Main image generation page, requires login."""
    # Check if user is logged in. If not, redirect to login page.
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    if request.method == "POST":
        prompt = request.form["prompt"]
        # Construct Pollinations direct image URL with watermark removal attempt
        # Added explicit size and nologo=true as discussed previously
        image_url = f"https://image.pollinations.ai/prompt/{prompt.replace(' ', '%20')}?width=512&height=512&nologo=true"
        return render_template("result.html", image_url=image_url, prompt=prompt)
        
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
