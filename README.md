# Hand Sign Recognition System

A real-time hand sign recognition system that translates hand gestures into text and converts speech into hand sign images. Built using computer vision, machine learning, and agent-based modeling for bidirectional sign language communication.

## Features

- **Hand Sign to Text Translation**: Real-time recognition of hand signs using webcam
- **Speech to Hand Sign Translation**: Convert spoken words into corresponding hand sign images
- **Multi-Agent System**: Built with Mesa framework for agent-based modeling
- **Machine Learning**: Random Forest Classifier trained on hand landmark features
- **MediaPipe Integration**: Google's MediaPipe for accurate hand landmark detection
- **Smart Word Building**: Intelligent buffering system to prevent jittery predictions
- **Interactive GUI**: User-friendly interface for both translation modes

## Requirements

```
opencv-python
mediapipe
numpy
scikit-learn
pillow
speech-recognition
matplotlib
keyboard
mesa
```

## Installation

1. Clone this repository or download the project files

2. Install required dependencies:
```bash
pip install opencv-python mediapipe numpy scikit-learn pillow speechrecognition matplotlib keyboard mesa
```

3. Ensure you have a working webcam and microphone

## Usage

### Running the Application

```bash
python handsign_mesa.py
```

This launches the agent-based model that provides both translation modes through an interactive GUI.

### Training Your Own Model

If you want to retrain the model with new data:

1. **Collect Training Data**:
```bash
python collect_imgs.py
```
- Follow on-screen instructions
- Press 'Q' when ready to capture images
- 100 images will be captured per class (29 classes total)

2. **Create Dataset**:
```bash
python create_dataset.py
```
- Processes images using MediaPipe
- Extracts 84 hand landmark features per image
- Saves dataset as `data.pickle`

3. **Train the Model**:
```bash
python train_classifier.py
```
- Trains Random Forest Classifier
- Uses 60/40 train-test split
- Saves trained model to `model.p`
- Displays accuracy metrics

## Project Structure

```
├── handsign_mesa.py          # Main entry point with Mesa agents
├── gui_twoway.py              # GUI for bidirectional translation
├── collect_imgs.py            # Collect training images via webcam
├── create_dataset.py          # Extract features from images
├── train_classifier.py        # Train Random Forest model
├── checking_dataset.py        # Validate dataset integrity
├── model.p                    # Trained model (pickle file)
├── data/                      # Training images by class
│   ├── 4/                     # 'Next' confirmation gesture
│   ├── 9-34/                  # Alphabet letters (A-Z)
└── letters/                   # Hand sign images for display
```

## Supported Hand Signs

The system recognizes **29 different hand signs**:
- **Class 4**: Next (confirmation gesture to append letter)
- **Classes 9-34**: Alphabet letters including A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z

## How It Works

### Hand Sign to Text

1. **Video Capture**: Webcam captures real-time video feed
2. **Hand Detection**: MediaPipe detects 21 hand landmarks per hand
3. **Feature Extraction**: Coordinates are normalized and converted to 84 features
4. **Prediction**: Random Forest model classifies the hand sign
5. **Word Building**: Smart buffering system with majority voting prevents jitter
6. **Display**: Predicted letters are shown in the GUI

**WordBuilder System**: Uses a prediction buffer (size 200) to store temporary predictions. When "Next" gesture is detected, the most common letter from the buffer is appended to the word.

### Speech to Hand Sign

1. **Audio Capture**: Microphone records user's speech
2. **Speech Recognition**: Converts audio to text
3. **Mapping**: Each letter is mapped to its hand sign image
4. **Display**: Hand sign images are displayed sequentially in GUI

### Agent-Based Architecture

Uses Mesa framework for multi-agent system:
- **TranslatorAgent**: Autonomous agents handling specific translation tasks
- **TranslatorModel**: Coordinates multiple agents and manages interactions
- Each agent can trigger either hand-to-text or speech-to-hand translation

## Key Components

### MediaPipe Hand Landmark Detection
- Detects 21 landmarks per hand in 3D space
- Supports multi-hand detection (up to 2 hands)
- Configurable confidence thresholds
- Provides normalized coordinates for consistency

### Random Forest Classifier
- Ensemble learning method for robust classification
- Trained on 84 normalized features (42 per hand: x, y coordinates)
- Handles class imbalance with stratified sampling
- High accuracy with proper training data

### Word Builder Class
- **Prediction Buffering**: Stores last 200 predictions
- **Majority Voting**: Uses most common prediction when "Next" is triggered
- **Duplicate Prevention**: Avoids appending same letter twice consecutively
- **Space & Clear Functions**: Manage word formation

## Configuration

### Adjust Detection Confidence

In [gui_twoway.py](gui_twoway.py):
```python
hands = mp_hands.Hands(
    static_image_mode=False,
    min_detection_confidence=0.7,  # Range: 0.0-1.0
    min_tracking_confidence=0.7     # Range: 0.0-1.0
)
```
- Lower values = more sensitive but less stable
- Higher values = more stable but may miss some gestures

### Modify Buffer Size

In `WordBuilder` class:
```python
self.buffer_size = 200  # Adjust for stability vs responsiveness
```
- Larger buffer = more stable but slower response
- Smaller buffer = faster response but more jitter

## Model Performance

- **Algorithm**: Random Forest Classifier
- **Features**: 84 normalized hand landmark coordinates
- **Train/Test Split**: 60/40 with stratification
- **Sampling**: Stratified to maintain class balance
- **Accuracy**: Varies based on training data quality (typically 90%+)
