import pandas as pd

# Load the datasets
new_file = pd.read_csv("new_file.csv")
sampled_data = pd.read_csv("sampled_dataset.csv")  # or however you have it

# Merge using anti-join logic to remove rows from new_file that are in sampled_data
# Ensure columns are in the same order and types match
columns = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig',
           'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud']

# Optional: Make sure 'type' is treated the same in both
new_file['type'] = new_file['type'].astype(str)
sampled_data['type'] = sampled_data['type'].astype(str)

# Drop duplicate rows just in case
sampled_data = sampled_data[columns].drop_duplicates()
new_file = new_file[columns]

# Find rows in new_file that are NOT in sampled_data
filtered_data = new_file.merge(sampled_data, how='left', indicator=True).query('_merge == "left_only"').drop(columns=['_merge'])

# Save the result to a new CSV
filtered_data.to_csv("filtered_new_file.csv", index=False)

print("Filtered data saved to 'filtered_new_file.csv'")
print(f"Number of rows in filtered data: {len(filtered_data)}")
print(f"Number of rows in original data: {len(new_file)}")