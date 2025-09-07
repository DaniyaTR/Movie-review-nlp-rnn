import streamlit as st
import numpy as np
import tensorflow as tf
import os
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# Load word index for decoding
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Load and compile the model
if os.path.exists('simple_rnn_imdb_relu.h5'):
    try:
        model = load_model('simple_rnn_imdb_relu.h5')
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        st.success("Model loaded and compiled successfully!")
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        st.stop()
else:
    st.error("Model file 'simple_rnn_imdb_relu.h5' not found. Please ensure the file exists in the directory.")
    st.stop()

# Define functions
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    # Adjust maxlen to match the model's expected input (check model.input_shape)
    padded_review = sequence.pad_sequences([encoded_review], maxlen=100)
    return padded_review

# Streamlit UI
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to predict its sentiment (positive or negative).')

user_input = st.text_area('Movie Review')
if st.button('Classify'):
    if user_input:
        preprocessed_input = preprocess_text(user_input)
        
        try:
            prediction = model.predict(preprocessed_input)
            sentiment = 'positive' if prediction[0][0] > 0.5 else 'negative'
            st.write(f'Sentiment: {sentiment}')
            st.write(f'Prediction Score: {prediction[0][0]:.4f}')
            decoded_input = decode_review(preprocessed_input[0])
            st.write(f'Decoded Input: {decoded_input}')
        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")
    else:
        st.warning('Please enter a movie review to classify.')
else:
    st.write('Please enter a movie review.')