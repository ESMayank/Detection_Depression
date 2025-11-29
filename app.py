import streamlit as st
import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.corpus import stopwords
from nltk import stem
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Initialize stemmer and stopwords
stemmer = stem.SnowballStemmer('english')
stopwords_set = set(stopwords.words('english'))

# Load pre-trained model and vectorizer
@st.cache_resource
def load_model_and_vectorizer():
    try:
        model = joblib.load('Model/model.pkl')
        vectorizer = joblib.load('Model/vectorizer.pkl')
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

# Text preprocessing functions
def keep_alpha(s):
    """Remove URLs, special characters, and numbers"""
    non_url = re.sub(r"http\S+", "", s)
    res = re.sub('[^a-zA-Z\s]', '', non_url)
    res1 = re.sub('\n', '', res)
    return res1

def nlp_preprocessing(msg):
    """Apply NLP preprocessing: lowercase, remove stopwords, stemming"""
    try:
        msg = msg.lower()
        msg = [word for word in msg.split() if word not in stopwords_set]
        msg = " ".join([stemmer.stem(word) for word in msg])
    except Exception as e:
        print(e)
    return msg

def preprocess_text(text):
    """Complete preprocessing pipeline"""
    text = text.astype(str)
    text = text.str.strip()
    text = text.apply(keep_alpha)
    text = text.apply(nlp_preprocessing)
    text = text.str.strip()
    text.replace('', np.nan, inplace=True)
    return text.dropna()

# Streamlit page configuration
st.set_page_config(
    page_title="Depression Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🧠 Depression Detection System")
st.markdown("""
Using Machine Learning to analyze text and detect depression indicators.
This system uses Natural Language Processing and SVM classification.
""")

# Load model and vectorizer
model, vectorizer = load_model_and_vectorizer()

if model is None or vectorizer is None:
    st.error("Failed to load the model. Please ensure model.pkl and vectorizer.pkl are in the Model/ directory.")
    st.stop()

# Sidebar for options
st.sidebar.header("Options")
analysis_type = st.sidebar.radio(
    "Select Analysis Type",
    ["Single Text Analysis", "Batch Upload (CSV)", "About"]
)

# Single Text Analysis
if analysis_type == "Single Text Analysis":
    st.header("Single Text Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_text = st.text_area(
            "Enter text to analyze:",
            placeholder="Paste tweet or text here...",
            height=150
        )
    
    with col2:
        st.markdown("### Quick Tips")
        st.info("""
        • Paste tweets or text
        • The model analyzes depression indicators
        • Result shown instantly
        """)
    
    if st.button("🔍 Analyze", use_container_width=True):
        if user_text.strip():
            with st.spinner("Analyzing text..."):
                # Preprocess
                processed_text = preprocess_text(pd.Series([user_text]))[0]
                
                if processed_text:
                    # Transform and predict
                    X = vectorizer.transform([processed_text])
                    prediction = model.predict(X)[0]
                    probability = model.decision_function(X)[0]
                    
                    # Display results
                    st.markdown("---")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        if prediction == "YES":
                            st.error("### 😒 DEPRESSED")
                        else:
                            st.success("### 😊 NOT DEPRESSED")
                    
                    with col2:
                        st.metric("Prediction", prediction)
                    
                    with col3:
                        st.metric("Confidence Score", f"{abs(probability):.2f}")
                    
                    # Show processed text
                    with st.expander("View Processed Text"):
                        st.write(processed_text)
                else:
                    st.warning("Processed text is empty. Try with different input.")
        else:
            st.warning("Please enter some text to analyze.")

# Batch Upload Analysis
elif analysis_type == "Batch Upload (CSV)":
    st.header("Batch Analysis")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file with text column",
        type=['csv'],
        help="CSV must have a 'tweet' or 'text' column"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Find text column
            text_column = None
            for col in ['tweet', 'text', 'content', 'message']:
                if col in df.columns:
                    text_column = col
                    break
            
            if text_column is None:
                st.error(f"No suitable text column found. Available columns: {df.columns.tolist()}")
            else:
                st.write(f"Found {len(df)} rows. Using column: '{text_column}'")
                
                if st.button("🔄 Analyze All", use_container_width=True):
                    with st.spinner("Processing all texts..."):
                        # Preprocess all texts
                        processed_texts = preprocess_text(df[text_column].copy())
                        
                        # Create results dataframe
                        results_df = pd.DataFrame()
                        results_df['Original Text'] = df[text_column].head(len(processed_texts)).values
                        results_df['Processed Text'] = processed_texts.values
                        
                        # Predict
                        X = vectorizer.transform(processed_texts)
                        predictions = model.predict(X)
                        probabilities = model.decision_function(X)
                        
                        results_df['Prediction'] = predictions
                        results_df['Confidence'] = np.abs(probabilities)
                        
                        # Display statistics
                        st.markdown("---")
                        col1, col2, col3, col4 = st.columns(4)
                        
                        depressed_count = (predictions == "YES").sum()
                        not_depressed_count = (predictions == "NO").sum()
                        
                        with col1:
                            st.metric("Total Analyzed", len(predictions))
                        with col2:
                            st.metric("😒 Depressed", depressed_count)
                        with col3:
                            st.metric("😊 Not Depressed", not_depressed_count)
                        with col4:
                            if len(predictions) > 0:
                                depression_rate = (depressed_count / len(predictions)) * 100
                                st.metric("Depression Rate", f"{depression_rate:.1f}%")
                        
                        # Display results table
                        st.markdown("### Results Table")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv,
                            file_name="depression_analysis_results.csv",
                            mime="text/csv"
                        )
                        
        except Exception as e:
            st.error(f"Error processing file: {e}")

# About Section
elif analysis_type == "About":
    st.header("About This System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Model Information")
        st.info("""
        **Algorithm:** Support Vector Machine (SVM)
        
        **Feature Extraction:** TF-IDF Vectorizer
        
        **Training Data:** 2,510 Twitter tweets
        
        **Classes:** Depressed / Not Depressed
        
        **Accuracy:** ~85-90%
        """)
    
    with col2:
        st.subheader("🔧 Text Processing")
        st.info("""
        **Steps:**
        1. Remove URLs & special characters
        2. Convert to lowercase
        3. Remove stopwords
        4. Apply stemming
        5. TF-IDF vectorization
        6. SVM classification
        """)
    
    st.subheader("⚠️ Disclaimer")
    st.warning("""
    This system is for **research and educational purposes only**.
    It should not be used for clinical diagnosis or professional mental health assessment.
    If you or someone you know is struggling with depression, please seek help from qualified mental health professionals.
    """)
    
    st.subheader("📁 Project Structure")
    st.code("""
    Model/
    ├── model.pkl          # Trained SVM model
    └── vectorizer.pkl     # TF-IDF vectorizer
    
    Datasets/
    ├── dataset_combined_2510_new.csv
    └── preprocessed_input_data.csv
    
    app.py                 # Streamlit application
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Depression Detection System using Machine Learning | 2024</p>
</div>
""", unsafe_allow_html=True)
