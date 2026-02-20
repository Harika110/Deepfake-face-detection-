import os
import cv2
import torch
import numpy as np
import base64
import torchvision.transforms as transforms
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import timm
import torch.nn as nn
import uuid
import time
from io import BytesIO
from PIL import Image

# Define the model class (same as in your training script)
class InceptionNextLSTMModel(nn.Module):
    def __init__(self, num_classes, hidden_size=512, num_layers=2, dropout=0.2):
        super(InceptionNextLSTMModel, self).__init__()

        # Load the InceptionNeXt model without the classifier head
        self.base_model = timm.create_model('inception_next_tiny', pretrained=True, num_classes=0)

        # Define feature dimension for InceptionNeXt tiny
        self.feature_dim = 768  # This is the feature dimension for inception_next_tiny

        # Global Average Pooling to convert feature maps to vectors
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Fully connected layer for classification
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # *2 for bidirectional

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Extract features from InceptionNeXt
        features = self.base_model.forward_features(x)

        # Apply global average pooling to get feature vectors
        features = self.global_pool(features)

        # Flatten to [batch_size, channels]
        features = features.reshape(features.size(0), -1)

        # Add sequence dimension for LSTM [batch_size, 1, channels]
        features = features.unsqueeze(1)

        # Pass through LSTM
        lstm_out, _ = self.lstm(features)

        # Take the output from the last time step
        lstm_out = lstm_out[:, -1, :]

        # Apply dropout
        lstm_out = self.dropout(lstm_out)

        # Classification layer
        output = self.fc(lstm_out)

        return output

# Initialize Flask app
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max upload size

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = InceptionNextLSTMModel(num_classes=2)

# Load the saved model weights
MODEL_PATH = 'weights/best_model_epoch_7.pt'  # Update with your model path
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Warning: Could not load model from {MODEL_PATH}. Error: {str(e)}")
    print("Using untrained model for demonstration purposes.")

model.to(device)
model.eval()

# Define the image transformation (same as in training)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Class names
class_names = ['fake', 'real']

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_frames(video_path, max_frames=20):
    """Extract frames from a video file and convert to base64"""
    frames = []
    frame_base64 = []
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return [], []
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Video info: {total_frames} total frames, {fps} FPS")
    
    # Calculate frame interval to extract evenly distributed frames
    if total_frames <= max_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [int(i) for i in np.linspace(0, total_frames-1, max_frames)]
    
    print(f"Extracting {len(frame_indices)} frames at indices: {frame_indices}")
    
    # Extract frames
    frame_count = 0
    success = True
    
    while success and frame_count < total_frames:
        success, frame = cap.read()
        
        if not success:
            break
            
        if frame_count in frame_indices:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            
            # Convert frame to base64
            pil_img = Image.fromarray(frame_rgb)
            # Resize for thumbnail to reduce size
            pil_img.thumbnail((640, 480), Image.LANCZOS)
            buffer = BytesIO()
            pil_img.save(buffer, format="JPEG", quality=85)
            img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
            frame_base64.append(f"data:image/jpeg;base64,{img_str}")
            
            print(f"Processed frame {frame_count}")
            
        frame_count += 1
            
    cap.release()
    
    print(f"Extracted {len(frames)} frames from video")
    return frames, frame_base64

def predict_video(video_path):
    """Process video and make prediction"""
    # Extract frames from the video
    frames, frame_base64 = extract_frames(video_path)
    
    if not frames:
        return {"error": "Could not extract frames from video"}, []
    
    # Process each frame and get predictions
    predictions = []
    frame_scores = []
    
    with torch.no_grad():
        for i, frame in enumerate(frames):
            # Apply transformations
            input_tensor = transform(frame).unsqueeze(0).to(device)
            
            # Get model prediction
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            
            # Get the predicted class and confidence
            confidence, predicted_class = torch.max(probabilities, 1)
            
            predictions.append(predicted_class.item())
            frame_scores.append({
                'class': class_names[predicted_class.item()],
                'confidence': float(confidence.item()),
                'image': frame_base64[i]
            })
            
            print(f"Frame {i}: Class={class_names[predicted_class.item()]}, Confidence={confidence.item():.4f}")
    
    # Determine overall prediction (majority vote)
    fake_count = predictions.count(0)  # Count of 'fake' predictions
    real_count = predictions.count(1)  # Count of 'real' predictions
    
    final_class = 0 if fake_count > real_count else 1
    confidence = max(fake_count, real_count) / len(predictions)
    
    result = {
        'prediction': class_names[final_class],
        'confidence': confidence,
        'frame_count': len(frames),
        'fake_frames': fake_count,
        'real_frames': real_count
    }
    
    print(f"Final prediction: {class_names[final_class]} with confidence {confidence:.4f}")
    
    # Return both the overall result and individual frame results with base64 images
    return result, frame_scores

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'})
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No video selected'})
    
    if file and allowed_file(file.filename):
        # Secure the filename and save the file temporarily
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        print(f"Saved uploaded file to {file_path}")
        
        try:
            # Process the video and get prediction
            result, frame_scores = predict_video(file_path)
            
            # Delete the temporary file
            os.remove(file_path)
            print(f"Deleted temporary file {file_path}")
            
            # Prepare response with base64 images
            response = {
                'result': result,
                'frames': [
                    {
                        'image': frame['image'],
                        'class': frame['class'],
                        'confidence': frame['confidence']
                    }
                    for frame in frame_scores
                    if frame['class'] == 'fake'  # Only include fake frames
                ]
            }
            
            return jsonify(response)
        except Exception as e:
            import traceback
            print(f"Error processing video: {str(e)}")
            print(traceback.format_exc())
            
            # Clean up temporary file in case of error
            if os.path.exists(file_path):
                os.remove(file_path)
                
            return jsonify({'error': f"Error processing video: {str(e)}"})
    
    return jsonify({'error': 'Invalid file format. Allowed formats: mp4, avi, mov, mkv'})

if __name__ == '__main__':
    app.run(debug=True)
