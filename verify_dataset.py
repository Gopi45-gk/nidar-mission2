import os
import glob
import yaml

def verify():
    base_path = r"c:\Users\gopik\OneDrive\Desktop\nidar mission 2\datasets\yellow_plants"
    train_images = os.path.join(base_path, "train", "images")
    train_labels = os.path.join(base_path, "train", "labels")
    
    print(f"Checking {train_images}")
    if os.path.exists(train_images):
        imgs = glob.glob(os.path.join(train_images, "*.jpg"))
        print(f"Found {len(imgs)} images.")
    else:
        print("Train images folder not found!")

    print(f"Checking {train_labels}")
    if os.path.exists(train_labels):
        lbls = glob.glob(os.path.join(train_labels, "*.txt"))
        print(f"Found {len(lbls)} label files.")
    else:
        print("Train labels folder not found!")
        
    # Create a robust data.yaml
    data = {
        'path': base_path,
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'names': {0: 'yellow_leaf'}
    }
    
    with open(os.path.join(base_path, 'data_fixed.yaml'), 'w') as f:
        yaml.dump(data, f)
        
    print("Created data_fixed.yaml")

if __name__ == "__main__":
    verify()
