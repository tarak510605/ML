"""
Deep Learning Model for Math Question Topic Classification

This script builds, trains, and evaluates a neural network model
using the preprocessed data from preprocessing.py.

Model: Sequential Neural Network for multi-class text classification
Input: Padded sequences of math questions
Output: Topic classification predictions
"""

import os
import numpy as np
import joblib
import random
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ============================================================================
# STEP 1: LOAD PREPROCESSED DATA
# ============================================================================
print("=" * 70)
print("LOADING PREPROCESSED DATA")
print("=" * 70)

# Define paths to preprocessed data
data_folder = "preprocessed_data"
X_path = os.path.join(data_folder, "X_questions.npy")
y_path = os.path.join(data_folder, "y_topics.npy")
tokenizer_path = os.path.join(data_folder, "tokenizer.pkl")
label_encoder_path = os.path.join(data_folder, "label_encoder.pkl")

# Load the preprocessed arrays
X_full = np.load(X_path)  # Padded sequences of questions
y_full = np.load(y_path)  # Encoded topic labels

# Use only half the dataset for faster training
half_size = len(X_full) // 2
X = X_full[:half_size]
y = y_full[:half_size]

# Load tokenizer and label encoder for metadata
tokenizer = joblib.load(tokenizer_path)
label_encoder = joblib.load(label_encoder_path)

print(f"✓ Loaded full dataset: {X_full.shape[0]} samples")
print(f"✓ Using half dataset: {X.shape[0]} samples")
print(f"✓ X shape: {X.shape}")
print(f"✓ y shape: {y.shape}")
print(f"✓ Number of unique topics: {len(label_encoder.classes_)}")
print(f"✓ Vocabulary size: {len(tokenizer.word_index)}")

# ============================================================================
# STEP 2: PREPARE DATA FOR TRAINING
# ============================================================================
print("\n" + "=" * 70)
print("PREPARING TRAIN/TEST SPLIT")
print("=" * 70)

# Convert labels to categorical (one-hot encoding) for multi-class classification
num_classes = len(label_encoder.classes_)
y_categorical = to_categorical(y, num_classes=num_classes)

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training samples: {X_train.shape[0]}")
print(f"✓ Testing samples: {X_test.shape[0]}")
print(f"✓ Sequence length: {X_train.shape[1]}")
print(f"✓ Number of classes: {num_classes}")

# ============================================================================
# STEP 3: BUILD DEEP LEARNING MODEL ARCHITECTURE
# ============================================================================
print("\n" + "=" * 70)
print("BUILDING MODEL ARCHITECTURE")
print("=" * 70)

# Model hyperparameters
vocab_size = len(tokenizer.word_index) + 1  # +1 for padding token
embedding_dim = 128  # Dimension of word embeddings
max_length = X.shape[1]  # Maximum sequence length
lstm_units = 128  # Number of LSTM units

# Build Sequential model
model = Sequential([
    # Embedding layer: converts word indices to dense vectors
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_length,
        name="embedding_layer"
    ),
    
    # Bidirectional LSTM layer: captures context from both directions
    Bidirectional(
        LSTM(lstm_units, return_sequences=True),
        name="bidirectional_lstm_1"
    ),
    
    # Dropout for regularization to prevent overfitting
    Dropout(0.3, name="dropout_1"),
    
    # Second Bidirectional LSTM layer for deeper feature extraction
    Bidirectional(
        LSTM(64, return_sequences=False),
        name="bidirectional_lstm_2"
    ),
    
    # Dropout layer
    Dropout(0.3, name="dropout_2"),
    
    # Dense hidden layer with ReLU activation
    Dense(128, activation='relu', name="dense_hidden"),
    
    # Dropout layer
    Dropout(0.2, name="dropout_3"),
    
    # Output layer: softmax for multi-class classification
    Dense(num_classes, activation='softmax', name="output_layer")
], name="Math_Topic_Classifier_Half")

# Compile the model
model.compile(
    optimizer='adam',  # Adam optimizer with adaptive learning rate
    loss='categorical_crossentropy',  # Standard loss for multi-class classification
    metrics=['accuracy']  # Track accuracy during training
)

# Print model architecture
print("\n📊 MODEL ARCHITECTURE:")
model.summary()

# ============================================================================
# STEP 4: TRAIN THE MODEL
# ============================================================================
print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)

# Define callbacks for better training
callbacks = [
    # Early stopping: stop training if validation loss doesn't improve
    EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    
    # Reduce learning rate when validation loss plateaus
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

# Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,  # Maximum number of epochs
    batch_size=64,  # Batch size for training
    callbacks=callbacks,
    verbose=1  # Show training progress
)

print("\n✅ Training completed!")

# ============================================================================
# STEP 5: EVALUATE MODEL PERFORMANCE
# ============================================================================
print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# Evaluate on training data
train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
print(f"\n📈 TRAINING METRICS:")
print(f"   Training Loss:     {train_loss:.4f}")
print(f"   Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")

# Evaluate on test data
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n📊 TEST METRICS:")
print(f"   Test Loss:     {test_loss:.4f}")
print(f"   Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# ============================================================================
# STEP 6: GENERATE PREDICTIONS
# ============================================================================
print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

# Make predictions on test set
print("\n🔮 Predicting on test data...")
y_pred_probabilities = model.predict(X_test, verbose=0)

# Convert probabilities to class predictions
y_pred_classes = np.argmax(y_pred_probabilities, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# ============================================================================
# STEP 7: DISPLAY SAMPLE PREDICTIONS
# ============================================================================
print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS (First 10 Test Examples)")
print("=" * 70)

# Display first 10 predictions with confidence scores
num_samples_to_show = min(10, len(X_test))

for i in range(num_samples_to_show):
    true_label_idx = y_true_classes[i]
    pred_label_idx = y_pred_classes[i]
    confidence = y_pred_probabilities[i][pred_label_idx]
    
    true_topic = label_encoder.classes_[true_label_idx]
    pred_topic = label_encoder.classes_[pred_label_idx]
    
    match_symbol = "✓" if true_label_idx == pred_label_idx else "✗"
    
    print(f"\n{match_symbol} Sample {i+1}:")
    print(f"   True Topic:      {true_topic}")
    print(f"   Predicted Topic: {pred_topic}")
    print(f"   Confidence:      {confidence:.2%}")

# ============================================================================
# STEP 8: DETAILED PREDICTION STATISTICS
# ============================================================================
print("\n" + "=" * 70)
print("PREDICTION STATISTICS")
print("=" * 70)

# Calculate overall statistics
correct_predictions = np.sum(y_pred_classes == y_true_classes)
total_predictions = len(y_test)
accuracy_percentage = (correct_predictions / total_predictions) * 100

print(f"\n📊 Overall Performance:")
print(f"   Total Test Samples:    {total_predictions}")
print(f"   Correct Predictions:   {correct_predictions}")
print(f"   Incorrect Predictions: {total_predictions - correct_predictions}")
print(f"   Accuracy:              {accuracy_percentage:.2f}%")

# Show prediction confidence distribution
mean_confidence = np.mean(np.max(y_pred_probabilities, axis=1))
print(f"\n🎯 Prediction Confidence:")
print(f"   Average Confidence: {mean_confidence:.2%}")

# ============================================================================
# STEP 9: SAVE THE TRAINED MODEL
# ============================================================================
print("\n" + "=" * 70)
print("SAVING MODEL")
print("=" * 70)

model_save_path = os.path.join(data_folder, "trained_model.h5")
model.save(model_save_path)
print(f"✅ Model saved to: {model_save_path}")

# ============================================================================
# STEP 10: GENERATE SAMPLE QUESTIONS USING LSTM LANGUAGE MODEL
# ============================================================================
print("\n" + "=" * 70)
print("TRAINING LSTM QUESTION GENERATOR FOR RANDOM TOPICS")
print("=" * 70)

# Load cleaned dataset to get questions by topic
cleaned_csv_path = os.path.join(data_folder, "cleaned_dataset.csv")
if os.path.exists(cleaned_csv_path):
    df_cleaned = pd.read_csv(cleaned_csv_path)
    
    # Group questions by topic
    questions_by_topic = defaultdict(list)
    for _, row in df_cleaned.iterrows():
        questions_by_topic[row['topic']].append(row['question'])
    
    # Select 3 random topics
    all_topics = list(questions_by_topic.keys())
    num_topics_to_generate = min(3, len(all_topics))
    selected_topics = random.sample(all_topics, num_topics_to_generate)
    
    print(f"\nRandomly selected {num_topics_to_generate} topics for generation:")
    for i, topic in enumerate(selected_topics, 1):
        print(f"  {i}. {topic}")
    
    def train_char_level_lstm_generator(questions, epochs=10, seq_length=40):
        """Train a character-level LSTM to generate questions"""
        # Combine all questions into one text
        text = ' <START> ' + ' <START> '.join(questions) + ' <END> '
        
        # Create character mappings
        chars = sorted(list(set(text)))
        char_to_idx = {c: i for i, c in enumerate(chars)}
        idx_to_char = {i: c for i, c in enumerate(chars)}
        vocab_size = len(chars)
        
        # Prepare sequences
        sequences = []
        next_chars = []
        for i in range(0, len(text) - seq_length):
            sequences.append(text[i:i + seq_length])
            next_chars.append(text[i + seq_length])
        
        if len(sequences) == 0:
            return None, None, None, None
        
        # Vectorize
        X_gen = np.zeros((len(sequences), seq_length, vocab_size), dtype=np.float32)
        y_gen = np.zeros((len(sequences), vocab_size), dtype=np.float32)
        
        for i, seq in enumerate(sequences):
            for j, char in enumerate(seq):
                X_gen[i, j, char_to_idx[char]] = 1
            y_gen[i, char_to_idx[next_chars[i]]] = 1
        
        # Build LSTM generator model
        gen_model = Sequential([
            keras.layers.LSTM(128, input_shape=(seq_length, vocab_size), return_sequences=True),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(128),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(vocab_size, activation='softmax')
        ], name="Question_Generator_LSTM")
        
        gen_model.compile(loss='categorical_crossentropy', optimizer='adam')
        
        # Train quietly
        gen_model.fit(X_gen, y_gen, batch_size=64, epochs=epochs, verbose=0)
        
        return gen_model, char_to_idx, idx_to_char, seq_length
    
    def generate_question_lstm(gen_model, char_to_idx, idx_to_char, seq_length, temperature=0.7, max_length=150):
        """Generate a new question using trained LSTM"""
        if gen_model is None:
            return "What is the value?"
        
        vocab_size = len(char_to_idx)
        
        # Start with <START> token
        start_seq = ' <START> '
        
        # Pad or truncate to seq_length
        if len(start_seq) < seq_length:
            start_seq = ' ' * (seq_length - len(start_seq)) + start_seq
        else:
            start_seq = start_seq[-seq_length:]
        
        generated = start_seq
        
        for _ in range(max_length):
            # Prepare input
            x_pred = np.zeros((1, seq_length, vocab_size), dtype=np.float32)
            for j, char in enumerate(generated[-seq_length:]):
                if char in char_to_idx:
                    x_pred[0, j, char_to_idx[char]] = 1
            
            # Predict next character
            preds = gen_model.predict(x_pred, verbose=0)[0]
            
            # Sample with temperature
            preds = np.asarray(preds).astype('float64')
            preds = np.log(preds + 1e-10) / temperature
            exp_preds = np.exp(preds)
            preds = exp_preds / np.sum(exp_preds)
            
            next_idx = np.random.choice(len(preds), p=preds)
            next_char = idx_to_char[next_idx]
            
            generated += next_char
            
            # Stop at <END> or if we have a complete question
            if '<END>' in generated or (len(generated) > 20 and generated.strip().endswith('?')):
                break
        
        # Extract question between <START> and <END>
        question = generated.split('<START>')[-1].split('<END>')[0].strip()
        
        # Clean up and format
        question = question.strip()
        if not question:
            question = "What is the solution"
        
        # Ensure it ends with ?
        if not question.endswith('?'):
            question += '?'
        
        # Capitalize first letter
        question = question[0].upper() + question[1:] if question else question
        
        return question
    
    # Generate 3 questions per topic using LSTM
    print("\n" + "─" * 70)
    print("Training LSTM generators and generating questions...")
    print("─" * 70)
    
    for topic_idx, topic in enumerate(selected_topics, 1):
        print(f"\nTOPIC {topic_idx}: {topic}")
        print("─" * 70)
        
        topic_questions = questions_by_topic[topic]
        
        # Train a small LSTM generator for this topic
        print(f"  Training LSTM on {len(topic_questions)} questions from this topic...")
        gen_model, char_to_idx, idx_to_char, seq_length = train_char_level_lstm_generator(
            topic_questions, epochs=15, seq_length=40
        )
        
        if gen_model is not None:
            print(f"  Generating 3 new questions...\n")
            for q_num in range(1, 4):
                generated_q = generate_question_lstm(gen_model, char_to_idx, idx_to_char, seq_length, temperature=0.8)
                print(f"  Q{q_num}: {generated_q}")
        else:
            print(f"  ⚠️  Not enough data to train generator for this topic")
    
    print("\n" + "=" * 70)
    print(f"✓ Generated {num_topics_to_generate * 3} questions using LSTM from {num_topics_to_generate} random topics")
else:
    print(f"\n⚠️  Could not find {cleaned_csv_path} for question generation")
    print("   Skipping automatic question generation.")

print("\n" + "=" * 70)
print("🎉 MODEL TRAINING AND EVALUATION COMPLETE!")
print("=" * 70)
