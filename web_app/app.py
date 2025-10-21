"""
Streamlit web interface for Human Pose Estimation.

This module provides a user-friendly web interface for uploading images,
processing them with pose estimation, and viewing results.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pose_estimator import PoseEstimator, create_sample_image
from config_manager import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Human Pose Estimation",
    page_icon="🤸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if 'pose_estimator' not in st.session_state:
        st.session_state.pose_estimator = None
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None
    if 'pose_detected' not in st.session_state:
        st.session_state.pose_detected = False
    if 'landmark_coordinates' not in st.session_state:
        st.session_state.landmark_coordinates = []

def create_pose_estimator() -> PoseEstimator:
    """Create and configure PoseEstimator based on settings."""
    return PoseEstimator(
        static_image_mode=config.get('pose_estimation.static_image_mode', True),
        model_complexity=config.get('pose_estimation.model_complexity', 1),
        smooth_landmarks=config.get('pose_estimation.smooth_landmarks', True),
        enable_segmentation=config.get('pose_estimation.enable_segmentation', False),
        smooth_segmentation=config.get('pose_estimation.smooth_segmentation', True),
        min_detection_confidence=config.get('pose_estimation.min_detection_confidence', 0.5),
        min_tracking_confidence=config.get('pose_estimation.min_tracking_confidence', 0.5),
    )

def process_uploaded_image(uploaded_file, estimator: PoseEstimator) -> tuple:
    """Process uploaded image and return results."""
    try:
        # Convert uploaded file to image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Process image
        rgb_image, landmarks = estimator.process_image(image_array)
        
        if landmarks:
            # Draw landmarks
            annotated_image = estimator.draw_landmarks(
                rgb_image,
                landmarks,
                landmark_color=tuple(config.get('visualization.landmark_color', [0, 255, 0])),
                connection_color=tuple(config.get('visualization.connection_color', [255, 0, 0])),
                landmark_thickness=config.get('visualization.landmark_thickness', 2),
                connection_thickness=config.get('visualization.connection_thickness', 2),
                landmark_radius=config.get('visualization.landmark_radius', 3),
            )
            
            # Get landmark coordinates
            coordinates = estimator.get_landmark_coordinates(landmarks)
            
            return annotated_image, True, coordinates
        else:
            return rgb_image, False, []
            
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        st.error(f"Error processing image: {str(e)}")
        return None, False, []

def display_landmark_info(coordinates: list) -> None:
    """Display landmark information in a formatted way."""
    if not coordinates:
        st.warning("No landmarks detected")
        return
    
    st.subheader("📊 Landmark Information")
    
    # Create columns for landmark data
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Landmarks", len(coordinates))
    
    with col2:
        st.metric("Detection Confidence", "High" if len(coordinates) > 20 else "Medium")
    
    with col3:
        st.metric("Pose Quality", "Good" if len(coordinates) > 25 else "Fair")
    
    # Display landmark coordinates in a table
    st.subheader("📍 Landmark Coordinates")
    
    # Create DataFrame for better display
    import pandas as pd
    
    landmark_data = []
    landmark_names = [
        "Nose", "Left Eye Inner", "Left Eye", "Left Eye Outer", "Right Eye Inner",
        "Right Eye", "Right Eye Outer", "Left Ear", "Right Ear", "Mouth Left",
        "Mouth Right", "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
        "Left Wrist", "Right Wrist", "Left Pinky", "Right Pinky", "Left Index",
        "Right Index", "Left Thumb", "Right Thumb", "Left Hip", "Right Hip",
        "Left Knee", "Right Knee", "Left Ankle", "Right Ankle", "Left Heel",
        "Right Heel", "Left Foot Index", "Right Foot Index"
    ]
    
    for i, (x, y, z) in enumerate(coordinates):
        landmark_name = landmark_names[i] if i < len(landmark_names) else f"Landmark {i}"
        landmark_data.append({
            "Landmark": landmark_name,
            "X": f"{x:.3f}",
            "Y": f"{y:.3f}",
            "Z": f"{z:.3f}"
        })
    
    df = pd.DataFrame(landmark_data)
    st.dataframe(df, use_container_width=True)

def main() -> None:
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🤸 Human Pose Estimation</h1>', unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model settings
    st.sidebar.subheader("Model Settings")
    model_complexity = st.sidebar.selectbox(
        "Model Complexity",
        options=[0, 1, 2],
        index=1,
        help="Higher complexity = more accurate but slower"
    )
    
    min_detection_confidence = st.sidebar.slider(
        "Detection Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Minimum confidence for pose detection"
    )
    
    # Visualization settings
    st.sidebar.subheader("Visualization Settings")
    landmark_color = st.sidebar.color_picker(
        "Landmark Color",
        value="#00FF00",
        help="Color for pose landmarks"
    )
    
    connection_color = st.sidebar.color_picker(
        "Connection Color",
        value="#FF0000",
        help="Color for pose connections"
    )
    
    # Convert colors to BGR format
    landmark_bgr = tuple(int(landmark_color[i:i+2], 16) for i in (4, 2, 0))
    connection_bgr = tuple(int(connection_color[i:i+2], 16) for i in (4, 2, 0))
    
    # Update configuration
    config.set('pose_estimation.model_complexity', model_complexity)
    config.set('pose_estimation.min_detection_confidence', min_detection_confidence)
    config.set('visualization.landmark_color', list(landmark_bgr))
    config.set('visualization.connection_color', list(connection_bgr))
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image containing a person for pose estimation"
        )
        
        # Sample image button
        if st.button("🎯 Use Sample Image"):
            # Create sample image
            sample_path = Path("data/sample_images/sample_person.jpg")
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            create_sample_image(sample_path)
            
            # Process sample image
            estimator = create_pose_estimator()
            try:
                annotated_image, pose_detected, coordinates = estimator.estimate_pose_from_image(
                    sample_path,
                    save_result=False,
                    show_result=False
                )
                
                st.session_state.processed_image = annotated_image
                st.session_state.pose_detected = pose_detected
                st.session_state.landmark_coordinates = coordinates
                
                st.success("Sample image processed successfully!")
                
            except Exception as e:
                st.error(f"Error processing sample image: {e}")
        
        # Process uploaded image
        if uploaded_file is not None:
            # Initialize estimator
            if st.session_state.pose_estimator is None:
                st.session_state.pose_estimator = create_pose_estimator()
            
            # Process image
            with st.spinner("Processing image..."):
                annotated_image, pose_detected, coordinates = process_uploaded_image(
                    uploaded_file, st.session_state.pose_estimator
                )
                
                if annotated_image is not None:
                    st.session_state.processed_image = annotated_image
                    st.session_state.pose_detected = pose_detected
                    st.session_state.landmark_coordinates = coordinates
                    
                    if pose_detected:
                        st.success("✅ Pose detected successfully!")
                    else:
                        st.warning("⚠️ No pose detected in the image")
    
    with col2:
        st.subheader("📊 Results")
        
        if st.session_state.processed_image is not None:
            # Display processed image
            st.image(
                st.session_state.processed_image,
                caption="Pose Estimation Result",
                use_column_width=True
            )
            
            # Display pose detection status
            if st.session_state.pose_detected:
                st.markdown('<p class="success-message">✅ Pose Successfully Detected</p>', unsafe_allow_html=True)
            else:
                st.markdown('<p class="error-message">❌ No Pose Detected</p>', unsafe_allow_html=True)
            
            # Display landmark information
            display_landmark_info(st.session_state.landmark_coordinates)
            
            # Download button
            if st.session_state.pose_detected:
                # Convert image for download
                download_image = cv2.cvtColor(st.session_state.processed_image, cv2.COLOR_RGB2BGR)
                
                # Create download button
                st.download_button(
                    label="💾 Download Result",
                    data=cv2.imencode('.jpg', download_image)[1].tobytes(),
                    file_name="pose_estimation_result.jpg",
                    mime="image/jpeg"
                )
        else:
            st.info("👆 Upload an image or use the sample image to see results here")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>🤸 Human Pose Estimation powered by MediaPipe | Built with Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
