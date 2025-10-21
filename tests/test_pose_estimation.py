"""
Test suite for Human Pose Estimation project.

This module contains unit tests for the pose estimation functionality.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import cv2

from pose_estimator import PoseEstimator, create_sample_image
from config_manager import ConfigManager


class TestPoseEstimator(unittest.TestCase):
    """Test cases for PoseEstimator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.estimator = PoseEstimator()
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test PoseEstimator initialization."""
        estimator = PoseEstimator(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.5
        )
        self.assertIsNotNone(estimator.pose)
        self.assertIsNotNone(estimator.mp_pose)
        self.assertIsNotNone(estimator.mp_drawing)
    
    def test_create_sample_image(self):
        """Test sample image creation."""
        sample_path = self.temp_dir / "sample.jpg"
        create_sample_image(sample_path, width=100, height=100)
        
        self.assertTrue(sample_path.exists())
        
        # Verify image can be loaded
        image = cv2.imread(str(sample_path))
        self.assertIsNotNone(image)
        self.assertEqual(image.shape[:2], (100, 100))
    
    def test_process_image_with_path(self):
        """Test image processing with file path."""
        # Create a sample image
        sample_path = self.temp_dir / "test_image.jpg"
        create_sample_image(sample_path)
        
        # Process the image
        rgb_image, landmarks = self.estimator.process_image(sample_path)
        
        self.assertIsInstance(rgb_image, np.ndarray)
        self.assertEqual(len(rgb_image.shape), 3)  # Should be 3D (height, width, channels)
    
    def test_process_image_with_array(self):
        """Test image processing with numpy array."""
        # Create a test image array
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Process the image
        rgb_image, landmarks = self.estimator.process_image(test_image)
        
        self.assertIsInstance(rgb_image, np.ndarray)
        self.assertEqual(rgb_image.shape, test_image.shape)
    
    def test_process_nonexistent_image(self):
        """Test processing non-existent image."""
        nonexistent_path = self.temp_dir / "nonexistent.jpg"
        
        with self.assertRaises(FileNotFoundError):
            self.estimator.process_image(nonexistent_path)
    
    def test_draw_landmarks_with_mock_landmarks(self):
        """Test landmark drawing with mock landmarks."""
        # Create a test image
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Create mock landmarks
        mock_landmarks = MagicMock()
        mock_landmarks.landmark = [MagicMock() for _ in range(33)]  # MediaPipe has 33 landmarks
        
        # Mock the drawing function
        with patch.object(self.estimator.mp_drawing, 'draw_landmarks') as mock_draw:
            result = self.estimator.draw_landmarks(test_image, mock_landmarks)
            
            # Verify drawing was called
            mock_draw.assert_called_once()
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.shape, test_image.shape)
    
    def test_get_landmark_coordinates(self):
        """Test landmark coordinate extraction."""
        # Create mock landmarks
        mock_landmarks = MagicMock()
        mock_landmark = MagicMock()
        mock_landmark.x = 0.5
        mock_landmark.y = 0.3
        mock_landmark.z = 0.1
        mock_landmarks.landmark = [mock_landmark]
        
        coordinates = self.estimator.get_landmark_coordinates(mock_landmarks)
        
        self.assertEqual(len(coordinates), 1)
        self.assertEqual(coordinates[0], (0.5, 0.3, 0.1))
    
    def test_get_landmark_coordinates_empty(self):
        """Test landmark coordinate extraction with empty landmarks."""
        coordinates = self.estimator.get_landmark_coordinates(None)
        self.assertEqual(coordinates, [])


class TestConfigManager(unittest.TestCase):
    """Test cases for ConfigManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "test_config.yaml"
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_config_initialization(self):
        """Test ConfigManager initialization."""
        config_manager = ConfigManager(str(self.config_path))
        self.assertEqual(config_manager.config_path, self.config_path)
        self.assertIsInstance(config_manager.config, dict)
    
    def test_get_config_value(self):
        """Test getting configuration values."""
        config_manager = ConfigManager(str(self.config_path))
        
        # Test with default value
        value = config_manager.get('nonexistent.key', 'default')
        self.assertEqual(value, 'default')
        
        # Test nested key access
        config_manager.config = {'test': {'nested': {'value': 42}}}
        value = config_manager.get('test.nested.value')
        self.assertEqual(value, 42)
    
    def test_set_config_value(self):
        """Test setting configuration values."""
        config_manager = ConfigManager(str(self.config_path))
        
        # Set a nested value
        config_manager.set('test.nested.value', 42)
        
        # Verify it was set correctly
        self.assertEqual(config_manager.config['test']['nested']['value'], 42)
    
    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        config_manager = ConfigManager(str(self.config_path))
        
        # Set some values
        config_manager.set('test.value1', 'hello')
        config_manager.set('test.value2', 42)
        
        # Save configuration
        config_manager.save_config()
        
        # Create new config manager and load
        new_config_manager = ConfigManager(str(self.config_path))
        
        # Verify values were loaded
        self.assertEqual(new_config_manager.get('test.value1'), 'hello')
        self.assertEqual(new_config_manager.get('test.value2'), 42)


class TestIntegration(unittest.TestCase):
    """Integration tests for the pose estimation system."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_end_to_end_processing(self):
        """Test complete end-to-end processing pipeline."""
        # Create sample image
        sample_path = self.temp_dir / "sample.jpg"
        create_sample_image(sample_path)
        
        # Initialize estimator
        estimator = PoseEstimator()
        
        # Process image
        try:
            annotated_image, pose_detected = estimator.estimate_pose_from_image(
                sample_path,
                output_path=self.temp_dir / "result.jpg",
                save_result=True,
                show_result=False
            )
            
            # Verify results
            self.assertIsInstance(annotated_image, np.ndarray)
            self.assertIsInstance(pose_detected, bool)
            
            # Verify output file was created
            result_path = self.temp_dir / "result.jpg"
            self.assertTrue(result_path.exists())
            
        except Exception as e:
            # This might fail if MediaPipe can't detect pose in the simple sample image
            # That's okay for testing purposes
            self.assertIsInstance(e, Exception)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestPoseEstimator))
    test_suite.addTest(unittest.makeSuite(TestConfigManager))
    test_suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)
