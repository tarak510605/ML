import os
import pandas as pd

folder_path = r"C:\Users\chowd\OneDrive\Documents\ADL\Project\datasets"

dataframes = []

for filename in os.listdir(folder_path):
    if filename.endswith("_test.csv"):
        file_path = os.path.join(folder_path, filename)

        df = pd.read_csv(file_path)

        if 'answer' in df.columns:
            df = df.drop(columns=['answer'])

        topic_name = filename.replace("_test.csv", "")
        print(f"{topic_name}")

        df['topic'] = topic_name

        dataframes.append(df)

if dataframes:
    combined_df = pd.concat(dataframes, ignore_index=True)

    output_file = os.path.join(folder_path, "math_test.csv")
    combined_df.to_csv(output_file, index=False)

    print(f"\n✅ Combined file created successfully: {output_file}")
else:
    print("⚠️ No '_test.csv' files found in the specified folder.")