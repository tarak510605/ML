import os
import pandas as pd

# Folder path
folder_path = r"C:\Users\chowd\OneDrive\Documents\ADL\Project\datasets\"

# List to store DataFrames
dataframes = []

# Loop through all CSV files ending with '_train.csv'
for filename in os.listdir(folder_path):
    if filename.endswith("_train.csv"):
        file_path = os.path.join(folder_path, filename)
        print(f"Processing: {filename}")

        # Read CSV
        df = pd.read_csv(file_path)

        # Remove 'answer' column if it exists
        if 'answer' in df.columns:
            df = df.drop(columns=['answer'])

        # Extract topic name from filename (remove _train.csv)
        topic_name = filename.replace("_train.csv", "")

        # Add topic column
        df['topic'] = topic_name

        # Append to list
        dataframes.append(df)

# Combine all DataFrames into one
if dataframes:
    combined_df = pd.concat(dataframes, ignore_index=True)

    # Save as math_train.csv
    output_file = os.path.join(folder_path, "math_train.csv")
    combined_df.to_csv(output_file, index=False)

    print(f"\n✅ Combined file created successfully: {output_file}")
else:
    print("⚠️ No '_train.csv' files found in the specified folder.")
