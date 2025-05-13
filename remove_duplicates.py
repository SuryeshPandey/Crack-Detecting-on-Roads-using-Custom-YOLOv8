# Path to your file
input_path = "data//rdd2022_val.txt"
output_path = "data/rdd2022_val_cleaned.txt"

# Read all lines
with open(input_path, 'r') as f:
    lines = f.readlines()

# Remove duplicates while preserving order
seen = set()
unique_lines = []
for line in lines:
    if line not in seen:
        seen.add(line)
        unique_lines.append(line)

# Write unique lines to a new file
with open(output_path, 'w') as f:
    f.writelines(unique_lines)

print(f"✅ Done! Cleaned file saved as: {output_path}")
