"""
Human Pose Estimation Module

This module provides functionality for detecting and visualizing human pose landmarks
using Google's MediaPipe library. It includes utilities for processing images,
drawing pose landmarks, and saving results.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseEstimator:
    """
    A class for human pose estimation using MediaPipe.
    
    This class provides methods to detect pose landmarks in images and videos,
    with configurable parameters for detection accuracy and visualization.
    """
    
    def __init__(
        self,
        static_image_mode: bool = True,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        smooth_segmentation: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """
        Initialize the PoseEstimator.
        
        Args:
            static_image_mode: Whether to treat input as static images or video stream
            model_complexity: Model complexity (0, 1, or 2)
            smooth_landmarks: Whether to smooth landmarks across frames
            enable_segmentation: Whether to enable pose segmentation
            smooth_segmentation: Whether to smooth segmentation across frames
            min_detection_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for pose tracking
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=enable_segmentation,
            smooth_segmentation=smooth_segmentation,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        
        logger.info("PoseEstimator initialized successfully")
    
    def process_image(self, image: Union[str, Path, np.ndarray]) -> Tuple[np.ndarray, Optional[mp.solutions.pose.PoseLandmarks]]:
        """
        Process an image to detect pose landmarks.
        
        Args:
            image: Path to image file or numpy array of image data
            
        Returns:
            Tuple of (processed_image, pose_landmarks)
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            image_array = cv2.imread(str(image_path))
            if image_array is None:
                raise ValueError(f"Could not load image: {image_path}")
        else:
            image_array = image.copy()
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.pose.process(rgb_image)
        
        logger.info(f"Processed image, pose detected: {results.pose_landmarks is not None}")
        
        return rgb_image, results.pose_landmarks
    
    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks: mp.solutions.pose.PoseLandmarks,
        landmark_color: Tuple[int, int, int] = (0, 255, 0),
        connection_color: Tuple[int, int, int] = (255, 0, 0),
        landmark_thickness: int = 2,
        connection_thickness: int = 2,
        landmark_radius: int = 3,
    ) -> np.ndarray:
        """
        Draw pose landmarks and connections on the image.
        
        Args:
            image: Input image as numpy array
            landmarks: Detected pose landmarks
            landmark_color: Color for landmarks (BGR format)
            connection_color: Color for connections (BGR format)
            landmark_thickness: Thickness of landmark circles
            connection_thickness: Thickness of connection lines
            landmark_radius: Radius of landmark circles
            
        Returns:
            Annotated image with pose landmarks drawn
        """
        annotated_image = image.copy()
        
        # Create drawing specifications
        landmark_spec = self.mp_drawing.DrawingSpec(
            color=landmark_color,
            thickness=landmark_thickness,
            circle_radius=landmark_radius
        )
        connection_spec = self.mp_drawing.DrawingSpec(
            color=connection_color,
            thickness=connection_thickness
        )
        
        # Draw landmarks and connections
        self.mp_drawing.draw_landmarks(
            annotated_image,
            landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_spec,
            connection_spec
        )
        
        return annotated_image
    
    def estimate_pose_from_image(
        self,
        image_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        save_result: bool = True,
        show_result: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """
        Complete pose estimation pipeline for a single image.
        
        Args:
            image_path: Path to input image
            output_path: Path to save annotated image (optional)
            save_result: Whether to save the result
            show_result: Whether to display the result
            
        Returns:
            Tuple of (annotated_image, pose_detected)
        """
        try:
            # Process image
            rgb_image, landmarks = self.process_image(image_path)
            
            if landmarks:
                # Draw landmarks
                annotated_image = self.draw_landmarks(rgb_image, landmarks)
                pose_detected = True
                logger.info("Pose landmarks detected and drawn")
            else:
                annotated_image = rgb_image.copy()
                pose_detected = False
                logger.warning("No pose landmarks detected")
            
            # Save result if requested
            if save_result and output_path:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_path), cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
                logger.info(f"Result saved to: {output_path}")
            
            # Show result if requested
            if show_result:
                self._display_image(annotated_image, "Human Pose Estimation")
            
            return annotated_image, pose_detected
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {str(e)}")
            raise
    
    def _display_image(self, image: np.ndarray, title: str = "Image") -> None:
        """Display image using matplotlib."""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.imshow(image)
        plt.title(title)
        plt.axis('off')
        plt.show()
    
    def get_landmark_coordinates(self, landmarks: mp.solutions.pose.PoseLandmarks) -> List[Tuple[float, float, float]]:
        """
        Extract landmark coordinates from pose landmarks.
        
        Args:
            landmarks: Detected pose landmarks
            
        Returns:
            List of (x, y, z) coordinates for each landmark
        """
        if not landmarks:
            return []
        
        coordinates = []
        for landmark in landmarks.landmark:
            coordinates.append((landmark.x, landmark.y, landmark.z))
        
        return coordinates
    
    def __del__(self) -> None:
        """Clean up resources."""
        if hasattr(self, 'pose'):
            self.pose.close()
        logger.info("PoseEstimator resources cleaned up")


def create_sample_image(output_path: Union[str, Path], width: int = 640, height: int = 480) -> None:
    """
    Create a simple sample image for testing purposes.
    
    Args:
        output_path: Path where to save the sample image
        width: Image width
        height: Image height
    """
    # Create a simple image with a rectangle (representing a person)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Draw a simple stick figure
    cv2.rectangle(image, (width//2-50, height//2-100), (width//2+50, height//2+100), (255, 255, 255), -1)
    cv2.circle(image, (width//2, height//2-80), 20, (255, 255, 255), -1)
    
    # Add some text
    cv2.putText(image, "Sample Person", (width//2-80, height//2+150), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Save image
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    logger.info(f"Sample image created at: {output_path}")


if __name__ == "__main__":
    # Example usage
    estimator = PoseEstimator()
    
    # Create sample image if it doesn't exist
    sample_path = Path("data/sample_images/sample_person.jpg")
    if not sample_path.exists():
        create_sample_image(sample_path)
    
    # Process the sample image
    try:
        annotated_image, pose_detected = estimator.estimate_pose_from_image(
            sample_path,
            output_path="data/output_images/result.jpg",
            show_result=True
        )
        print(f"Pose detected: {pose_detected}")
    except Exception as e:
        print(f"Error: {e}")
