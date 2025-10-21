# Human Pose Estimation

A comprehensive human pose estimation project using Google's MediaPipe library. This project provides multiple interfaces (CLI, Web UI) for detecting and visualizing human pose landmarks in images.

## Features

- **Accurate Pose Detection**: Uses MediaPipe's state-of-the-art pose estimation models
- **Web Interface**: Beautiful Streamlit-based web application for easy interaction
- **Command Line Interface**: Powerful CLI for batch processing and automation
- **Configurable**: YAML-based configuration system for easy customization
- **Rich Visualization**: Detailed landmark information and coordinate extraction
- **Testing**: Comprehensive test suite with unit and integration tests
- **Type Hints**: Full type annotations for better code maintainability
- **Logging**: Structured logging for debugging and monitoring

## Quick Start

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Human-Pose-Estimation.git
   cd Human-Pose-Estimation
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create sample data**:
   ```bash
   python src/cli.py create-sample
   ```

### Web Interface (Recommended)

Launch the Streamlit web application:

```bash
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8501` and:
- Upload an image or use the sample image
- Adjust settings in the sidebar
- View results with detailed landmark information
- Download annotated images

### Command Line Interface

Process a single image:
```bash
python src/cli.py process image.jpg --output result.jpg
```

Batch process multiple images:
```bash
python src/cli.py batch input_folder/ --output-dir results/
```

Process with custom settings:
```bash
python src/cli.py process image.jpg --model-complexity 2 --confidence 0.7
```

## 📁 Project Structure

```
human-pose-estimation/
├── src/                          # Source code
│   ├── pose_estimator.py        # Core pose estimation functionality
│   ├── config_manager.py        # Configuration management
│   └── cli.py                   # Command-line interface
├── web_app/                     # Web application
│   └── app.py                   # Streamlit web interface
├── tests/                       # Test suite
│   └── test_pose_estimation.py  # Unit and integration tests
├── config/                      # Configuration files
│   └── config.yaml             # Main configuration
├── data/                        # Data directories
│   ├── sample_images/          # Sample images for testing
│   └── output_images/          # Generated results
├── models/                      # Model storage (if needed)
├── logs/                        # Log files
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The project uses YAML configuration files for easy customization. Edit `config/config.yaml` to adjust:

- **Model Settings**: Complexity, confidence thresholds, smoothing options
- **Visualization**: Colors, thickness, landmark appearance
- **File Paths**: Input/output directories
- **Logging**: Log levels and formats

Example configuration:
```yaml
pose_estimation:
  model_complexity: 1  # 0=fast, 1=balanced, 2=accurate
  min_detection_confidence: 0.5
  smooth_landmarks: true

visualization:
  landmark_color: [0, 255, 0]    # Green landmarks
  connection_color: [255, 0, 0]  # Red connections
```

## 🔧 API Usage

### Basic Usage

```python
from src.pose_estimator import PoseEstimator

# Initialize estimator
estimator = PoseEstimator(
    model_complexity=1,
    min_detection_confidence=0.5
)

# Process an image
annotated_image, pose_detected = estimator.estimate_pose_from_image(
    "path/to/image.jpg",
    output_path="result.jpg",
    save_result=True
)

print(f"Pose detected: {pose_detected}")
```

### Advanced Usage

```python
from src.pose_estimator import PoseEstimator
from src.config_manager import ConfigManager

# Load configuration
config = ConfigManager("config/config.yaml")

# Initialize with custom settings
estimator = PoseEstimator(
    model_complexity=config.get('pose_estimation.model_complexity', 1),
    min_detection_confidence=config.get('pose_estimation.min_detection_confidence', 0.5)
)

# Process image and get detailed results
rgb_image, landmarks = estimator.process_image("image.jpg")

if landmarks:
    # Draw landmarks with custom colors
    annotated_image = estimator.draw_landmarks(
        rgb_image,
        landmarks,
        landmark_color=(0, 255, 0),
        connection_color=(255, 0, 0)
    )
    
    # Extract landmark coordinates
    coordinates = estimator.get_landmark_coordinates(landmarks)
    print(f"Found {len(coordinates)} landmarks")
```

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific test file
python tests/test_pose_estimation.py
```

## Pose Landmarks

The system detects 33 pose landmarks including:

- **Face**: Nose, eyes, ears, mouth
- **Upper Body**: Shoulders, elbows, wrists, fingers
- **Lower Body**: Hips, knees, ankles, feet

Each landmark provides:
- **X, Y coordinates**: Normalized position (0-1)
- **Z coordinate**: Depth estimation
- **Visibility**: Confidence score

## Visualization Features

- **Landmark Points**: Customizable colored circles
- **Skeleton Connections**: Lines connecting related landmarks
- **Coordinate Display**: Tabular view of all landmark positions
- **Confidence Metrics**: Detection quality indicators
- **Export Options**: Save annotated images in various formats

## Troubleshooting

### Common Issues

1. **No pose detected**:
   - Ensure the image contains a clear view of a person
   - Try adjusting the detection confidence threshold
   - Use a higher model complexity setting

2. **Poor detection quality**:
   - Increase model complexity (0 → 1 → 2)
   - Adjust lighting conditions
   - Ensure person is fully visible in frame

3. **Installation issues**:
   - Ensure Python 3.8+ is installed
   - Use virtual environment: `python -m venv venv && source venv/bin/activate`
   - Install dependencies: `pip install -r requirements.txt`

### Performance Tips

- **Model Complexity 0**: Fastest, good for real-time applications
- **Model Complexity 1**: Balanced speed and accuracy (recommended)
- **Model Complexity 2**: Most accurate, slower processing

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `python -m pytest tests/`
6. Commit your changes: `git commit -m "Add feature"`
7. Push to the branch: `git push origin feature-name`
8. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Google MediaPipe**: For the excellent pose estimation models
- **Streamlit**: For the beautiful web interface framework
- **OpenCV**: For image processing capabilities
- **NumPy**: For numerical computations

## Additional Resources

- [MediaPipe Pose Documentation](https://google.github.io/mediapipe/solutions/pose.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [OpenCV Python Tutorials](https://opencv-python-tutroals.readthedocs.io/)

## Bug Reports

If you encounter any issues, please:
1. Check the troubleshooting section above
2. Search existing issues on GitHub
3. Create a new issue with:
   - Description of the problem
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, Python version, etc.)


# Human-Pose-Estimation
