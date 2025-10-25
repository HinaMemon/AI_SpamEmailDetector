import os
import cv2
import easyocr
import pickle
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

# -----------------------------
# Load Trained Model and Vectorizer
import os
import joblib

# Get absolute base directory (the folder containing app/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Correct paths using absolute references
model_path = os.path.join(BASE_DIR, "models", "spam_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# Debug print (optional – to confirm path)
print("Model Path:", model_path)

# Load model and vectorizer
with open(model_path, "rb") as f:
    model = joblib.load(f)

with open(vectorizer_path, "rb") as f:
    vectorizer = joblib.load(f)


# Initialize EasyOCR Reader
reader = easyocr.Reader(['en'])

# -----------------------------
# Create Main Window
# -----------------------------
ctk.set_appearance_mode("dark")  # "light" or "dark"
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("📧 Spam Email Detection")
app.geometry("850x600")

# -----------------------------
# Heading Label
# -----------------------------
heading_label = ctk.CTkLabel(
    app,
    text="📧 AI-Based Spam Email Detection",
    font=ctk.CTkFont(size=26, weight="bold"),
    text_color="#00BFFF"
)
heading_label.pack(pady=25)

# -----------------------------
# Image Display Area
# -----------------------------
image_label = ctk.CTkLabel(app, text="No image uploaded yet", width=400, height=200)
image_label.pack(pady=10)

# -----------------------------
# Result Label
# -----------------------------
result_label = ctk.CTkLabel(
    app,
    text="",
    font=ctk.CTkFont(size=20, weight="bold"),
    text_color="white"
)
result_label.pack(pady=10)

# -----------------------------
# Global Variables
# -----------------------------
uploaded_image_path = None
extracted_text = ""

# -----------------------------
# Upload Image Function
# -----------------------------
def upload_image():
    global uploaded_image_path, extracted_text
    file_path = filedialog.askopenfilename(
        title="Select Email Image",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
    )

    if file_path:
        uploaded_image_path = file_path
        img = Image.open(file_path)
        img.thumbnail((400, 300))

        # Use CTkImage for better display
        ctk_image = ctk.CTkImage(light_image=img, dark_image=img, size=(400, 300))
        image_label.configure(image=ctk_image, text="")
        image_label.image = ctk_image

        # Extract text using EasyOCR
        results = reader.readtext(file_path, detail=0)
        extracted_text = " ".join(results)
        messagebox.showinfo("Success", "Image uploaded and text extracted successfully!")

# -----------------------------
# Predict Spam or Not Spam
# -----------------------------
def show_result():
    global extracted_text
    if not extracted_text.strip():
        messagebox.showwarning("Warning", "Please upload an image first!")
        return

    # Transform text and predict
    input_data = vectorizer.transform([extracted_text])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result_label.configure(text="🚨 Spam Email Detected!", text_color="red")
    else:
        result_label.configure(text="✅ Not a Spam Email", text_color="green")

# -----------------------------
# Buttons
# -----------------------------
upload_btn = ctk.CTkButton(
    app,
    text="📤 Upload Email Image",
    command=upload_image,
    width=220,
    height=45,
    fg_color="#007BFF",
    hover_color="#0056b3",
    font=ctk.CTkFont(size=16, weight="bold")
)
upload_btn.pack(pady=20)

result_btn = ctk.CTkButton(
    app,
    text="🔍 Show Result",
    command=show_result,
    width=220,
    height=45,
    fg_color="#00BFFF",
    hover_color="#008CBA",
    font=ctk.CTkFont(size=16, weight="bold")
)
result_btn.pack(pady=10)

# -----------------------------
# Footer
# -----------------------------
footer_label = ctk.CTkLabel(
    app,
    text="Developed with ❤️ using Python, EasyOCR & Machine Learning",
    font=ctk.CTkFont(size=13),
    text_color="#B0C4DE"
)
footer_label.pack(side="bottom", pady=15)

# -----------------------------
# Run App
# -----------------------------
app.mainloop()

