import streamlit as st
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import pickle
import os
from PIL import Image
import tempfile

# Set page configuration
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="🖼️",
    layout="wide"
)

# Cache the models to avoid reloading on each run
@st.cache_resource
def load_models():
    """Load the trained models and tokenizer"""
    try:
        # Paths for the saved models and tokenizer
        model_path = "Model/model.keras"
        tokenizer_path = "Model/tokenizer.pkl"
        feature_extractor_path = "Model/feature_extractor.keras"
        
        # Load models
        caption_model = load_model(model_path)
        feature_extractor = load_model(feature_extractor_path)
        
        # Load tokenizer
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
            
        return caption_model, feature_extractor, tokenizer
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None

def generate_caption(image_path, caption_model, feature_extractor, tokenizer, max_length=34, img_size=224):
    """Generate caption for the given image"""
    try:
        # Preprocess the image
        img = load_img(image_path, target_size=(img_size, img_size))
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0)
        
        # Extract image features
        image_features = feature_extractor.predict(img_array, verbose=0)
        
        # Generate the caption
        in_text = "startseq"
        for i in range(max_length):
            sequence = tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=max_length)
            yhat = caption_model.predict([image_features, sequence], verbose=0)
            yhat_index = np.argmax(yhat)
            word = tokenizer.index_word.get(yhat_index, None)
            if word is None:
                break
            in_text += " " + word
            if word == "endseq":
                break
        
        # Clean the caption
        caption = in_text.replace("startseq", "").replace("endseq", "").strip()
        return caption
    
    except Exception as e:
        st.error(f"Error generating caption: {str(e)}")
        return "Could not generate caption"

def main():
    # App title and description
    st.title("🖼️ Image Caption Generator")
    st.markdown("---")
    st.write("Upload an image and generate a descriptive caption using AI-powered computer vision and NLP models!")
    
    # Load models
    with st.spinner("Loading AI models..."):
        caption_model, feature_extractor, tokenizer = load_models()
    
    if caption_model is None or feature_extractor is None or tokenizer is None:
        st.error("Failed to load models. Please check if all model files exist in the Model folder.")
        return
    
    st.success("✅ Models loaded successfully!")
    st.markdown("---")
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # Upload the image
        uploaded_image = st.file_uploader(
            "Choose an image file", 
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            help="Supported formats: JPG, JPEG, PNG, BMP, TIFF"
        )
        
        # Additional options
        st.subheader("⚙️ Settings")
        max_length = st.slider("Maximum caption length", min_value=10, max_value=50, value=34)
        img_size = st.selectbox("Image processing size", options=[224, 256, 299], index=0)
    
    with col2:
        st.header("🎯 Generated Caption")
        
        if uploaded_image is not None:
            # Display the uploaded image
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Generate caption button
            if st.button("🎪 Generate Caption", type="primary"):
                with st.spinner("Analyzing image and generating caption..."):
                    # Save the uploaded image temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
                        image.save(temp_file.name, 'JPEG')
                        temp_image_path = temp_file.name
                    
                    try:
                        # Generate caption
                        caption = generate_caption(
                            temp_image_path, 
                            caption_model, 
                            feature_extractor, 
                            tokenizer, 
                            max_length=max_length, 
                            img_size=img_size
                        )
                        
                        # Display the caption
                        st.markdown("### 📝 Generated Caption:")
                        st.success(f"**{caption.capitalize()}**")
                        
                        # Display confidence and additional info
                        st.info(f"📊 Caption generated with {len(caption.split())} words")
                        
                    finally:
                        # Clean up temporary file
                        os.unlink(temp_image_path)
        else:
            st.info("👆 Please upload an image to get started")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center'>"
        "<p>Built with ❤️ using Streamlit, TensorFlow, and Computer Vision + NLP</p>"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
    
    # streamlit run app.py