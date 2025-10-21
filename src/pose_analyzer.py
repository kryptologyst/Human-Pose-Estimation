"""
Enhanced visualization utilities for pose estimation results.

This module provides additional visualization features including
pose analysis, angle calculations, and interactive plots.
"""

import logging
from typing import List, Tuple, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class PoseAnalyzer:
    """
    Advanced pose analysis and visualization utilities.
    
    This class provides methods for analyzing pose landmarks,
    calculating angles, and creating interactive visualizations.
    """
    
    # Landmark indices for MediaPipe pose model
    LANDMARK_INDICES = {
        'nose': 0,
        'left_eye_inner': 1, 'left_eye': 2, 'left_eye_outer': 3,
        'right_eye_inner': 4, 'right_eye': 5, 'right_eye_outer': 6,
        'left_ear': 7, 'right_ear': 8,
        'mouth_left': 9, 'mouth_right': 10,
        'left_shoulder': 11, 'right_shoulder': 12,
        'left_elbow': 13, 'right_elbow': 14,
        'left_wrist': 15, 'right_wrist': 16,
        'left_pinky': 17, 'right_pinky': 18,
        'left_index': 19, 'right_index': 20,
        'left_thumb': 21, 'right_thumb': 22,
        'left_hip': 23, 'right_hip': 24,
        'left_knee': 25, 'right_knee': 26,
        'left_ankle': 27, 'right_ankle': 28,
        'left_heel': 29, 'right_heel': 30,
        'left_foot_index': 31, 'right_foot_index': 32
    }
    
    def __init__(self):
        """Initialize the PoseAnalyzer."""
        logger.info("PoseAnalyzer initialized")
    
    def calculate_angle(
        self, 
        point1: Tuple[float, float], 
        point2: Tuple[float, float], 
        point3: Tuple[float, float]
    ) -> float:
        """
        Calculate the angle between three points.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y) - vertex of the angle
            point3: Third point (x, y)
            
        Returns:
            Angle in degrees
        """
        # Convert to numpy arrays
        p1 = np.array(point1)
        p2 = np.array(point2)
        p3 = np.array(point3)
        
        # Calculate vectors
        v1 = p1 - p2
        v2 = p3 - p2
        
        # Calculate angle using dot product
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Avoid numerical errors
        
        angle = np.arccos(cos_angle)
        return np.degrees(angle)
    
    def analyze_pose_angles(self, coordinates: List[Tuple[float, float, float]]) -> Dict[str, float]:
        """
        Analyze key pose angles from landmark coordinates.
        
        Args:
            coordinates: List of (x, y, z) landmark coordinates
            
        Returns:
            Dictionary of angle measurements
        """
        if len(coordinates) < 33:
            logger.warning("Insufficient landmarks for angle analysis")
            return {}
        
        angles = {}
        
        try:
            # Left arm angles
            left_shoulder = coordinates[self.LANDMARK_INDICES['left_shoulder']][:2]
            left_elbow = coordinates[self.LANDMARK_INDICES['left_elbow']][:2]
            left_wrist = coordinates[self.LANDMARK_INDICES['left_wrist']][:2]
            
            angles['left_elbow_angle'] = self.calculate_angle(
                left_shoulder, left_elbow, left_wrist
            )
            
            # Right arm angles
            right_shoulder = coordinates[self.LANDMARK_INDICES['right_shoulder']][:2]
            right_elbow = coordinates[self.LANDMARK_INDICES['right_elbow']][:2]
            right_wrist = coordinates[self.LANDMARK_INDICES['right_wrist']][:2]
            
            angles['right_elbow_angle'] = self.calculate_angle(
                right_shoulder, right_elbow, right_wrist
            )
            
            # Left leg angles
            left_hip = coordinates[self.LANDMARK_INDICES['left_hip']][:2]
            left_knee = coordinates[self.LANDMARK_INDICES['left_knee']][:2]
            left_ankle = coordinates[self.LANDMARK_INDICES['left_ankle']][:2]
            
            angles['left_knee_angle'] = self.calculate_angle(
                left_hip, left_knee, left_ankle
            )
            
            # Right leg angles
            right_hip = coordinates[self.LANDMARK_INDICES['right_hip']][:2]
            right_knee = coordinates[self.LANDMARK_INDICES['right_knee']][:2]
            right_ankle = coordinates[self.LANDMARK_INDICES['right_ankle']][:2]
            
            angles['right_knee_angle'] = self.calculate_angle(
                right_hip, right_knee, right_ankle
            )
            
            # Torso angle (shoulder to hip)
            left_shoulder = coordinates[self.LANDMARK_INDICES['left_shoulder']][:2]
            right_shoulder = coordinates[self.LANDMARK_INDICES['right_shoulder']][:2]
            left_hip = coordinates[self.LANDMARK_INDICES['left_hip']][:2]
            
            # Calculate torso angle relative to vertical
            shoulder_center = ((left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2)
            hip_center = left_hip  # Use left hip as reference
            
            # Vector from hip to shoulder
            torso_vector = np.array(shoulder_center) - np.array(hip_center)
            vertical_vector = np.array([0, -1])  # Upward vector
            
            # Calculate angle between torso and vertical
            cos_angle = np.dot(torso_vector, vertical_vector) / np.linalg.norm(torso_vector)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angles['torso_angle'] = np.degrees(np.arccos(cos_angle))
            
        except (IndexError, KeyError) as e:
            logger.error(f"Error calculating angles: {e}")
            return {}
        
        return angles
    
    def create_interactive_pose_plot(self, coordinates: List[Tuple[float, float, float]]) -> go.Figure:
        """
        Create an interactive 3D plot of pose landmarks.
        
        Args:
            coordinates: List of (x, y, z) landmark coordinates
            
        Returns:
            Plotly figure object
        """
        if not coordinates:
            logger.warning("No coordinates provided for plotting")
            return go.Figure()
        
        # Extract x, y, z coordinates
        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]
        z_coords = [coord[2] for coord in coordinates]
        
        # Create 3D scatter plot
        fig = go.Figure(data=[
            go.Scatter3d(
                x=x_coords,
                y=y_coords,
                z=z_coords,
                mode='markers',
                marker=dict(
                    size=5,
                    color=z_coords,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Depth (Z)")
                ),
                text=[f"Landmark {i}" for i in range(len(coordinates))],
                hovertemplate="<b>%{text}</b><br>" +
                             "X: %{x:.3f}<br>" +
                             "Y: %{y:.3f}<br>" +
                             "Z: %{z:.3f}<extra></extra>"
            )
        ])
        
        # Add pose connections (simplified skeleton)
        connections = [
            # Head
            (0, 1), (0, 4),  # nose to eyes
            # Torso
            (11, 12), (11, 23), (12, 24), (23, 24),  # shoulders and hips
            # Left arm
            (11, 13), (13, 15),  # left shoulder to elbow to wrist
            # Right arm
            (12, 14), (14, 16),  # right shoulder to elbow to wrist
            # Left leg
            (23, 25), (25, 27),  # left hip to knee to ankle
            # Right leg
            (24, 26), (26, 28),  # right hip to knee to ankle
        ]
        
        for start_idx, end_idx in connections:
            if start_idx < len(coordinates) and end_idx < len(coordinates):
                fig.add_trace(go.Scatter3d(
                    x=[coordinates[start_idx][0], coordinates[end_idx][0]],
                    y=[coordinates[start_idx][1], coordinates[end_idx][1]],
                    z=[coordinates[start_idx][2], coordinates[end_idx][2]],
                    mode='lines',
                    line=dict(color='red', width=3),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        # Update layout
        fig.update_layout(
            title="Interactive 3D Pose Visualization",
            scene=dict(
                xaxis_title="X Coordinate",
                yaxis_title="Y Coordinate",
                zaxis_title="Z Coordinate (Depth)",
                aspectmode='data'
            ),
            width=800,
            height=600
        )
        
        return fig
    
    def create_angle_analysis_plot(self, angles: Dict[str, float]) -> go.Figure:
        """
        Create a bar chart showing pose angle analysis.
        
        Args:
            angles: Dictionary of angle measurements
            
        Returns:
            Plotly figure object
        """
        if not angles:
            logger.warning("No angles provided for plotting")
            return go.Figure()
        
        # Prepare data
        angle_names = list(angles.keys())
        angle_values = list(angles.values())
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=angle_names,
                y=angle_values,
                marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'],
                text=[f"{angle:.1f}°" for angle in angle_values],
                textposition='auto',
            )
        ])
        
        # Update layout
        fig.update_layout(
            title="Pose Angle Analysis",
            xaxis_title="Body Parts",
            yaxis_title="Angle (degrees)",
            yaxis=dict(range=[0, 180]),
            width=800,
            height=500
        )
        
        return fig
    
    def generate_pose_report(self, coordinates: List[Tuple[float, float, float]]) -> Dict[str, Any]:
        """
        Generate a comprehensive pose analysis report.
        
        Args:
            coordinates: List of (x, y, z) landmark coordinates
            
        Returns:
            Dictionary containing analysis results
        """
        report = {
            'landmark_count': len(coordinates),
            'angles': {},
            'statistics': {},
            'quality_metrics': {}
        }
        
        if not coordinates:
            return report
        
        # Calculate angles
        report['angles'] = self.analyze_pose_angles(coordinates)
        
        # Calculate statistics
        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]
        z_coords = [coord[2] for coord in coordinates]
        
        report['statistics'] = {
            'x_range': (min(x_coords), max(x_coords)),
            'y_range': (min(y_coords), max(y_coords)),
            'z_range': (min(z_coords), max(z_coords)),
            'pose_width': max(x_coords) - min(x_coords),
            'pose_height': max(y_coords) - min(y_coords)
        }
        
        # Quality metrics
        report['quality_metrics'] = {
            'landmark_density': len(coordinates) / 33.0,  # Normalized by expected landmarks
            'pose_completeness': min(len(coordinates) / 33.0, 1.0),
            'detection_confidence': 'High' if len(coordinates) > 25 else 'Medium' if len(coordinates) > 15 else 'Low'
        }
        
        return report


def create_pose_comparison_plot(
    coordinates1: List[Tuple[float, float, float]], 
    coordinates2: List[Tuple[float, float, float]],
    labels: Tuple[str, str] = ("Pose 1", "Pose 2")
) -> go.Figure:
    """
    Create a comparison plot between two poses.
    
    Args:
        coordinates1: First pose coordinates
        coordinates2: Second pose coordinates
        labels: Labels for the two poses
        
    Returns:
        Plotly figure object
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[labels[0], labels[1]],
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    # Plot first pose
    if coordinates1:
        x1 = [coord[0] for coord in coordinates1]
        y1 = [coord[1] for coord in coordinates1]
        z1 = [coord[2] for coord in coordinates1]
        
        fig.add_trace(
            go.Scatter3d(
                x=x1, y=y1, z=z1,
                mode='markers',
                marker=dict(size=5, color='blue'),
                name=labels[0]
            ),
            row=1, col=1
        )
    
    # Plot second pose
    if coordinates2:
        x2 = [coord[0] for coord in coordinates2]
        y2 = [coord[1] for coord in coordinates2]
        z2 = [coord[2] for coord in coordinates2]
        
        fig.add_trace(
            go.Scatter3d(
                x=x2, y=y2, z=z2,
                mode='markers',
                marker=dict(size=5, color='red'),
                name=labels[1]
            ),
            row=1, col=2
        )
    
    fig.update_layout(
        title="Pose Comparison",
        height=600,
        showlegend=False
    )
    
    return fig


if __name__ == "__main__":
    # Example usage
    analyzer = PoseAnalyzer()
    
    # Create sample coordinates (mock data)
    sample_coordinates = [
        (0.5, 0.1, 0.0),  # nose
        (0.4, 0.1, 0.0),  # left eye
        (0.6, 0.1, 0.0),  # right eye
        (0.3, 0.1, 0.0),  # left ear
        (0.7, 0.1, 0.0),  # right ear
        (0.4, 0.2, 0.0),  # mouth left
        (0.6, 0.2, 0.0),  # mouth right
        (0.2, 0.3, 0.0),  # left shoulder
        (0.8, 0.3, 0.0),  # right shoulder
        (0.1, 0.5, 0.0),  # left elbow
        (0.9, 0.5, 0.0),  # right elbow
        (0.0, 0.7, 0.0),  # left wrist
        (1.0, 0.7, 0.0),  # right wrist
        (0.2, 0.6, 0.0),  # left hip
        (0.8, 0.6, 0.0),  # right hip
        (0.1, 0.8, 0.0),  # left knee
        (0.9, 0.8, 0.0),  # right knee
        (0.0, 1.0, 0.0),  # left ankle
        (1.0, 1.0, 0.0),  # right ankle
    ]
    
    # Analyze pose
    angles = analyzer.analyze_pose_angles(sample_coordinates)
    print("Pose angles:", angles)
    
    # Generate report
    report = analyzer.generate_pose_report(sample_coordinates)
    print("Pose report:", report)
    
    # Create plots
    fig1 = analyzer.create_interactive_pose_plot(sample_coordinates)
    fig2 = analyzer.create_angle_analysis_plot(angles)
    
    print("Visualization plots created successfully!")
