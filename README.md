# Math Question Topic Classification Project

## Project Overview
This project implements a deep learning model to classify mathematical questions into topic categories using TensorFlow/Keras.

## Project Structure
```
project/
├── MathQuestionGeneratorApp.java    # Java-based question generator (Pseudo-RNN)
├── preprocessing.py                  # Data preprocessing and cleaning
├── train_model.py                    # Deep learning model training (NEW)
├── requirements.txt                  # Python dependencies (NEW)
├── Combine codes/
│   ├── combine_train.py              # Combines training CSV files
│   └── combine_test.py               # Combines test CSV files
├── combined_datasets/
│   └── math_test.csv                 # Combined test dataset (large file)
└── preprocessed_data/
    ├── X_questions.npy               # Preprocessed question sequences
    ├── y_topics.npy                  # Encoded topic labels
    ├── tokenizer.pkl                 # Saved tokenizer
    ├── label_encoder.pkl             # Saved label encoder
    ├── cleaned_dataset.csv           # Cleaned dataset
    └── trained_model.h5              # Trained model (after running train_model.py)
```

## Setup Instructions

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prerequisites
Before running `train_model.py`, ensure you have:
- Preprocessed data files in the `preprocessed_data/` folder
- Run `preprocessing.py` first if these files don't exist

## Running the Deep Learning Model

### Train the Model
```bash
python train_model.py
```

### What the Script Does:
1. **Loads preprocessed data** from `preprocessed_data/` folder
2. **Builds a deep neural network** with:
   - Embedding layer for word representations
   - Bidirectional LSTM layers for sequence processing
   - Dense layers with dropout for classification
3. **Trains the model** with:
   - 80-20 train-test split
   - Early stopping to prevent overfitting
   - Learning rate reduction on plateau
4. **Evaluates performance** showing:
   - Training and test accuracy/loss
   - Sample predictions with confidence scores
   - Overall prediction statistics
5. **Saves the trained model** to `preprocessed_data/trained_model.h5`

### Expected Output:
- Model architecture summary
- Training progress with epoch-by-epoch metrics
- Final training accuracy and loss
- Test accuracy and loss
- 10 sample predictions with confidence scores
- Overall prediction statistics

## Model Architecture
- **Embedding Layer**: Converts word indices to dense vectors (128-dim)
- **Bidirectional LSTM (1)**: 128 units with return_sequences=True
- **Dropout**: 30% regularization
- **Bidirectional LSTM (2)**: 64 units
- **Dropout**: 30% regularization
- **Dense Hidden Layer**: 128 units with ReLU
- **Dropout**: 20% regularization
- **Output Layer**: Softmax for multi-class classification

## Preprocessing (preprocessing.py)
If you need to reprocess the data:
```bash
python preprocessing.py
```

**Note**: Update the file path in `preprocessing.py` line 8 to point to your dataset location.

## Java Question Generator
To compile and run the Java question generator:
```bash
# Compile
javac MathQuestionGeneratorApp.java

# Run (ensure math_test.csv is in the same directory)
java MathQuestionGeneratorApp
```

## Requirements
- Python 3.8+
- TensorFlow 2.13+
- NumPy, Pandas, Scikit-learn
- Java 8+ (for the question generator)

## Notes
- The preprocessed data files can be large (>50MB)
- Training time depends on dataset size and available hardware
- GPU acceleration recommended for faster training
