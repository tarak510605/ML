"""
Dataset Splitting Script

This script splits the preprocessed dataset in half and saves both versions:
- Original full dataset remains in: preprocessed_data/X_questions.npy, y_topics.npy
- Half dataset saved to: preprocessed_data/X_questions_half.npy, y_topics_half.npy
"""

import os
import numpy as np
import joblib

# ============================================================================
# LOAD FULL DATASET
# ============================================================================
print("=" * 70)
print("LOADING FULL DATASET")
print("=" * 70)

data_folder = "preprocessed_data"
X_full_path = os.path.join(data_folder, "X_questions.npy")
y_full_path = os.path.join(data_folder, "y_topics.npy")

# Load the full preprocessed arrays
X_full = np.load(X_full_path)
y_full = np.load(y_full_path)

print(f"✓ Full dataset X shape: {X_full.shape}")
print(f"✓ Full dataset y shape: {y_full.shape}")
print(f"✓ Total samples: {len(X_full)}")

# ============================================================================
# SPLIT DATASET IN HALF
# ============================================================================
print("\n" + "=" * 70)
print("SPLITTING DATASET IN HALF")
print("=" * 70)

# Calculate the midpoint
half_size = len(X_full) // 2

# Split the data
X_half = X_full[:half_size]
y_half = y_full[:half_size]

print(f"✓ Half dataset size: {half_size} samples")
print(f"✓ Half X shape: {X_half.shape}")
print(f"✓ Half y shape: {y_half.shape}")

# ============================================================================
# SAVE HALF DATASET
# ============================================================================
print("\n" + "=" * 70)
print("SAVING HALF DATASET")
print("=" * 70)

X_half_path = os.path.join(data_folder, "X_questions_half.npy")
y_half_path = os.path.join(data_folder, "y_topics_half.npy")

np.save(X_half_path, X_half)
np.save(y_half_path, y_half)

print(f"✅ Saved half dataset X to: {X_half_path}")
print(f"✅ Saved half dataset y to: {y_half_path}")

# ============================================================================
# VERIFY FILES
# ============================================================================
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

print("\nFull dataset files:")
print(f"  - {X_full_path} ({os.path.getsize(X_full_path) / (1024**2):.2f} MB)")
print(f"  - {y_full_path} ({os.path.getsize(y_full_path) / (1024**2):.2f} MB)")

print("\nHalf dataset files:")
print(f"  - {X_half_path} ({os.path.getsize(X_half_path) / (1024**2):.2f} MB)")
print(f"  - {y_half_path} ({os.path.getsize(y_half_path) / (1024**2):.2f} MB)")

print("\n" + "=" * 70)
print("🎉 DATASET SPLIT COMPLETE!")
print("=" * 70)
print("\nYou now have:")
print("  1. Full dataset: X_questions.npy, y_topics.npy")
print("  2. Half dataset: X_questions_half.npy, y_topics_half.npy")
