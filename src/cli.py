"""
Command-line interface for Human Pose Estimation.

This module provides a CLI for processing images with pose estimation
without needing the web interface.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from pose_estimator import PoseEstimator, create_sample_image
from config_manager import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_data() -> None:
    """Create sample data for testing."""
    logger.info("Creating sample data...")
    
    # Create directories
    sample_dir = Path("data/sample_images")
    output_dir = Path("data/output_images")
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample images
    create_sample_image(sample_dir / "sample_person.jpg")
    create_sample_image(sample_dir / "sample_person_2.jpg", width=800, height=600)
    
    logger.info("Sample data created successfully!")


def process_image_cli(
    input_path: str,
    output_path: Optional[str] = None,
    model_complexity: int = 1,
    min_confidence: float = 0.5,
    show_result: bool = False
) -> None:
    """
    Process a single image using CLI.
    
    Args:
        input_path: Path to input image
        output_path: Path to save result (optional)
        model_complexity: Model complexity (0, 1, or 2)
        min_confidence: Minimum detection confidence
        show_result: Whether to display the result
    """
    try:
        # Initialize estimator
        estimator = PoseEstimator(
            model_complexity=model_complexity,
            min_detection_confidence=min_confidence
        )
        
        # Process image
        logger.info(f"Processing image: {input_path}")
        annotated_image, pose_detected = estimator.estimate_pose_from_image(
            input_path,
            output_path=output_path,
            save_result=output_path is not None,
            show_result=show_result
        )
        
        # Report results
        if pose_detected:
            logger.info("✅ Pose detected successfully!")
            print(f"✅ Pose detected in {input_path}")
        else:
            logger.warning("⚠️ No pose detected")
            print(f"⚠️ No pose detected in {input_path}")
        
        if output_path:
            print(f"📁 Result saved to: {output_path}")
            
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)


def batch_process_images(
    input_dir: str,
    output_dir: Optional[str] = None,
    model_complexity: int = 1,
    min_confidence: float = 0.5
) -> None:
    """
    Process multiple images in batch.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save results (optional)
        model_complexity: Model complexity (0, 1, or 2)
        min_confidence: Minimum detection confidence
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Find image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [
        f for f in input_path.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"❌ No image files found in: {input_dir}")
        sys.exit(1)
    
    print(f"📁 Found {len(image_files)} image(s) to process")
    
    # Initialize estimator
    estimator = PoseEstimator(
        model_complexity=model_complexity,
        min_detection_confidence=min_confidence
    )
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_file in image_files:
        try:
            output_path = None
            if output_dir:
                output_path = Path(output_dir) / f"result_{image_file.name}"
            
            annotated_image, pose_detected = estimator.estimate_pose_from_image(
                image_file,
                output_path=output_path,
                save_result=output_path is not None,
                show_result=False
            )
            
            if pose_detected:
                successful += 1
                print(f"✅ {image_file.name}: Pose detected")
            else:
                print(f"⚠️ {image_file.name}: No pose detected")
                
        except Exception as e:
            failed += 1
            print(f"❌ {image_file.name}: Error - {e}")
    
    # Summary
    print(f"\n📊 Batch processing complete:")
    print(f"   ✅ Successful: {successful}")
    print(f"   ⚠️ No pose detected: {len(image_files) - successful - failed}")
    print(f"   ❌ Failed: {failed}")


def main() -> None:
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Human Pose Estimation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single image
  python cli.py process image.jpg --output result.jpg
  
  # Process with custom settings
  python cli.py process image.jpg --model-complexity 2 --confidence 0.7
  
  # Batch process images
  python cli.py batch input_folder/ --output-dir results/
  
  # Create sample data
  python cli.py create-sample
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Process command
    process_parser = subparsers.add_parser('process', help='Process a single image')
    process_parser.add_argument('input', help='Input image path')
    process_parser.add_argument('--output', '-o', help='Output image path')
    process_parser.add_argument('--model-complexity', type=int, choices=[0, 1, 2], 
                              default=1, help='Model complexity (0=fast, 2=accurate)')
    process_parser.add_argument('--confidence', type=float, default=0.5,
                              help='Minimum detection confidence (0.0-1.0)')
    process_parser.add_argument('--show', action='store_true',
                              help='Display the result')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Process multiple images')
    batch_parser.add_argument('input_dir', help='Input directory containing images')
    batch_parser.add_argument('--output-dir', help='Output directory for results')
    batch_parser.add_argument('--model-complexity', type=int, choices=[0, 1, 2],
                            default=1, help='Model complexity (0=fast, 2=accurate)')
    batch_parser.add_argument('--confidence', type=float, default=0.5,
                            help='Minimum detection confidence (0.0-1.0)')
    
    # Create sample command
    sample_parser = subparsers.add_parser('create-sample', help='Create sample data')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'process':
        process_image_cli(
            args.input,
            args.output,
            args.model_complexity,
            args.confidence,
            args.show
        )
    elif args.command == 'batch':
        batch_process_images(
            args.input_dir,
            args.output_dir,
            args.model_complexity,
            args.confidence
        )
    elif args.command == 'create-sample':
        create_sample_data()


if __name__ == "__main__":
    main()
