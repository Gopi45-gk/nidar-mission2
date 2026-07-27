import os
import shutil

# Configurations
SOURCE_DIR_NAME = 'drive-download-20251229T154744Z-3-001'
BASE_DIR = 'dataset'
CLASS_NAME = 'yellow'

# Get absolute paths
current_dir = os.getcwd()
source_dir = os.path.join(current_dir, SOURCE_DIR_NAME)
target_dir = os.path.join(current_dir, BASE_DIR, CLASS_NAME)

print(f"Checking source directory: {source_dir}")

if not os.path.exists(source_dir):
    print(f"Error: Source directory '{source_dir}' not found.")
    exit(1)

# Create target directory
if not os.path.exists(target_dir):
    os.makedirs(target_dir)
    print(f"Created directory: {target_dir}")

# Move files
files = os.listdir(source_dir)
moved_count = 0

for f in files:
    src_path = os.path.join(source_dir, f)
    # Check if it's an image file
    if os.path.isfile(src_path) and f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        dst_path = os.path.join(target_dir, f)
        shutil.move(src_path, dst_path)
        moved_count += 1

print(f"Successfully moved {moved_count} images to '{target_dir}'.")
print(f"Important: For binary classification, you also need to add a 'green' (or healthy) folder inside '{os.path.join(current_dir, BASE_DIR)}' with images.")
