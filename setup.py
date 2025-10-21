#!/usr/bin/env python3
"""
Setup script for Human Pose Estimation project.

This script helps users set up the project environment,
install dependencies, and create necessary directories.
"""

import os
import sys
import subprocess
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """
    Run a shell command and return success status.
    
    Args:
        command: Command to execute
        description: Description of what the command does
        
    Returns:
        True if command succeeded, False otherwise
    """
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"Output: {e.stdout}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return False


def create_directories() -> None:
    """Create necessary project directories."""
    directories = [
        "data/sample_images",
        "data/output_images", 
        "models",
        "logs",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {directory}")


def install_dependencies() -> bool:
    """Install project dependencies."""
    return run_command(
        "pip install -r requirements.txt",
        "Installing dependencies"
    )


def create_sample_data() -> bool:
    """Create sample data for testing."""
    return run_command(
        "python src/cli.py create-sample",
        "Creating sample data"
    )


def run_tests() -> bool:
    """Run the test suite."""
    return run_command(
        "python -m pytest tests/ -v",
        "Running tests"
    )


def check_python_version() -> bool:
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def main():
    """Main setup function."""
    print("🤸 Human Pose Estimation - Project Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    print("\n📁 Creating project directories...")
    create_directories()
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    if not install_dependencies():
        print("❌ Failed to install dependencies. Please check requirements.txt")
        sys.exit(1)
    
    # Create sample data
    print("\n🎯 Creating sample data...")
    if not create_sample_data():
        print("⚠️ Failed to create sample data, but continuing...")
    
    # Run tests
    print("\n🧪 Running tests...")
    if not run_tests():
        print("⚠️ Some tests failed, but setup completed")
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Launch web interface: streamlit run web_app/app.py")
    print("2. Or use CLI: python src/cli.py --help")
    print("3. Check README.md for detailed usage instructions")


if __name__ == "__main__":
    main()
