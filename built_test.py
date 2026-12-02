import pandas as pd

# Load the full training dataset
df = pd.read_csv("train.csv")

# Sample 20 random rows (matching the 20 public projects run)
sample_df = df.sample(n=20, random_state=42)

# Save the true answers separately so you can check your predictions locally
sample_df[["project_id", "hours_spent"]].to_csv("test_ground_truth.csv", index=False)

# Drop the 3 target columns to match the exact schema of test.csv
target_cols = ["hours_spent", "log_hours", "hours_bucket"]
test_df = sample_df.drop(columns=[c for c in target_cols if c in sample_df.columns])

test_df.to_csv("test.csv", index=False)
print(f"Created test.csv with {len(test_df)} rows and {len(test_df.columns)} columns.")
print("Saved actual hours to test_ground_truth.csv for local verification.")