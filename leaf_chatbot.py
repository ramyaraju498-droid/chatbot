# leaf_chatbot.py

import streamlit as st
from PIL import Image
import numpy as np
import torch
import torch.nn as nn

# ------------------ Streamlit Page Config ------------------
st.set_page_config(
    page_title="Leaf Nutrition",
    page_icon="🌱",
    layout="centered"
)

# ------------------ LSTM Model Definition ------------------
class LeafLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers):
        super(LeafLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# ------------------ Load Dummy Model ------------------
input_size = 192
hidden_size = 128
output_size = 1
num_layers = 2

model = LeafLSTM(input_size, hidden_size, output_size, num_layers)
model.load_state_dict(torch.load("leaf_lstm_model.pth", map_location=torch.device('cpu')))
model.eval()

# ------------------ Preprocessing Function ------------------
def preprocess_image(image: Image.Image):
    image = image.resize((64, 64))
    arr = np.array(image) / 255.0
    seq = arr.reshape(64, -1)
    seq = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
    return seq

# ------------------ Map Chlorophyll to Nutrition Suggestion ------------------
def chlorophyll_to_nutrition(chl_value):
    if chl_value < 20:
        return "Low Chlorophyll: Apply Nitrogen-rich fertilizer (e.g., Urea 46%)"
    elif chl_value < 40:
        return "Moderate Chlorophyll: Apply balanced NPK fertilizer"
    elif chl_value < 60:
        return "Good Chlorophyll: Monitor and maintain irrigation"
    else:
        return "Healthy Chlorophyll: No action needed, keep monitoring"

# ------------------ Streamlit UI ------------------
st.title("Leaf Nutrition Chatbot")
st.write("Upload a leaf image and get nutrition suggestions based on chlorophyll levels!")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Leaf Image", use_column_width=True)
        st.write("Analyzing leaf...")

        seq = preprocess_image(image)

        with torch.no_grad():
            pred_chl = model(seq).item()

        suggestion = chlorophyll_to_nutrition(pred_chl)

        st.success(f"Predicted Chlorophyll Level: {pred_chl:.2f}")
        st.info(f"Nutrition Suggestion: {suggestion}")

    except Exception as e:
        st.error(f"Error processing image: {e}")
