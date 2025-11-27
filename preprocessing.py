import os
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib

# === Step 1: Load dataset ===
df = pd.read_csv("combined_datasets/math_test.csv")

print("Initial Data Preview:")
print(df.head())

# === Step 2: Clean text ===
def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z0-9\s\+\-\*\/\=\^\(\)\.\,]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df['question'] = df['question'].apply(clean_text)

# === Step 3: Drop duplicates & nulls ===
df.drop_duplicates(subset=['question'], inplace=True)
df.dropna(subset=['question', 'topic'], inplace=True)

print(f"\n✅ Total cleaned records: {len(df)}")

# === Step 4: Encode topics ===
label_encoder = LabelEncoder()
df['topic_encoded'] = label_encoder.fit_transform(df['topic'])
print("\nTopic classes:", label_encoder.classes_)

# === Step 5: Tokenization ===
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(df['question'])

word_index = tokenizer.word_index
print(f"\nVocabulary size: {len(word_index)}")

# === Step 6: Convert to sequences ===
sequences = tokenizer.texts_to_sequences(df['question'])

# === Step 7: Pad sequences ===
max_length = max(len(x) for x in sequences)
padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')

print(f"\nMax question length: {max_length}")
print(f"Padded sequence shape: {padded_sequences.shape}")

# === Step 8: Prepare data ===
X = padded_sequences
y = df['topic_encoded'].values

# === Step 9: Create output folder ===
output_folder = "preprocessed_data"
os.makedirs(output_folder, exist_ok=True)

# === Step 10: Save files ===
np.save(os.path.join(output_folder, "X_questions.npy"), X)
np.save(os.path.join(output_folder, "y_topics.npy"), y)
joblib.dump(tokenizer, os.path.join(output_folder, "tokenizer.pkl"))
joblib.dump(label_encoder, os.path.join(output_folder, "label_encoder.pkl"))
df.to_csv(os.path.join(output_folder, "cleaned_dataset.csv"), index=False)

print(f"\n📁 All files saved in folder: '{output_folder}'")
print("✅ Preprocessing completed successfully!")
