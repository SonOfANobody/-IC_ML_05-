import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="ASL Recognition - INTERNCRED", page_icon="🤟")

# 2. Load the trained model
@st.cache_resource
def load_my_model():
    # Ensure this matches the filename you saved earlier
    return tf.keras.models.load_model('sign_language_model.keras')

model = load_my_model()

# 3. Define the Alphabet (Mapping 0-24, skipping 9 for 'J')
alphabet = "ABCDEFGHIKLMNOPQRSTUVWXY"

# 4. App Header
st.title("🤟 ASL Alphabet Translator")
st.write("Upload an image of an ASL hand gesture to translate it into text.")
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/d/d0/American_Sign_Language_Alphabet.png/600px-American_Sign_Language_Alphabet.png", caption="ASL Reference Chart")

# 5. File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Hand Gesture', use_column_width=True)
    
    # 6. Preprocessing (Matching the training steps)
    # Convert to grayscale
    img_array = np.array(img.convert('L'))
    # Resize to 28x28
    img_resized = cv2.resize(img_array, (28, 28))
    # Normalize
    img_normalized = img_resized / 255.0
    # Reshape for model input: (batch_size, height, width, channels)
    img_final = img_normalized.reshape(1, 28, 28, 1)

    # 7. Prediction
    if st.button('Translate Gesture'):
        prediction = model.predict(img_final)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        # Display Result
        st.success(f"### Predicted Letter: **{alphabet[predicted_class]}**")
        st.info(f"Confidence Level: {confidence:.2f}%")

# Footer
st.markdown("---")
st.write("Developed by Muhammad Abdulkareem.")