import csv
import os
import shutil
import yaml

# Configuration
SOURCE_DIR = r"c:/Users/gopik/Downloads/Nidar Precision.v13i.tensorflow"
DEST_DIR = r"c:/Users/gopik/OneDrive/Desktop/nidar mission 2/datasets/yellow_plants"

def setup_directories():
    for split in ['train', 'val', 'test']:
        for subdir in ['images', 'labels']:
            os.makedirs(os.path.join(DEST_DIR, split, subdir), exist_ok=True)

def convert_bbox(size, box):
    # box: [xmin, ymin, xmax, ymax]
    # size: [width, height]
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def process_split(split_name, mapping_dict):
    # Map 'valid' to 'val' for YOLO standard if preferred, but 'valid' is fine if data.yaml points to it.
    # We will use 'valid' folder name in destination to match source logic or 'val'. YOLO usually likes 'val'.
    dest_split_name = 'val' if split_name == 'valid' else split_name
    
    csv_path = os.path.join(SOURCE_DIR, split_name, '_annotations.csv')
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} does not exist. Skipping.")
        return

    print(f"Processing {split_name}...")
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        # filename,width,height,class,xmin,ymin,xmax,ymax
        
        for row in reader:
            filename = row['filename']
            # Some exports might have path elements in filename, keep just basename
            filename = os.path.basename(filename)
            
            img_width = int(row['width'])
            img_height = int(row['height'])
            class_name = row['class']
            xmin = int(row['xmin'])
            ymin = int(row['ymin'])
            xmax = int(row['xmax'])
            ymax = int(row['ymax'])

            if class_name not in mapping_dict:
                mapping_dict[class_name] = len(mapping_dict)

            class_id = mapping_dict[class_name]
            bbox = convert_bbox((img_width, img_height), [xmin, ymin, xmax, ymax])

            # Prepare Label File
            txt_filename = os.path.splitext(filename)[0] + '.txt'
            txt_path = os.path.join(DEST_DIR, dest_split_name, 'labels', txt_filename)
            
            # Append to txt file (one image might have multiple objects)
            with open(txt_path, 'a') as txt_file:
                txt_file.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

            # Copy Image File (only once per image, check if exists to save time/io)
            src_img_path = os.path.join(SOURCE_DIR, split_name, filename)
            dest_img_path = os.path.join(DEST_DIR, dest_split_name, 'images', filename)
            
            if not os.path.exists(dest_img_path):
                if os.path.exists(src_img_path):
                    shutil.copy(src_img_path, dest_img_path)
                else:
                    print(f"Warning: Image {src_img_path} found in CSV but not on disk.")

def create_data_yaml(classes):
    # classes: dict {name: id}
    # Invert to {id: name}
    names = {v: k for k, v in classes.items()}
    
    yaml_content = {
        'path': os.path.abspath(DEST_DIR),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': names
    }
    
    with open(os.path.join(DEST_DIR, 'data.yaml'), 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
    print(f"Created data.yaml with classes: {names}")

def main():
    setup_directories()
    class_mapping = {}
    
    process_split('train', class_mapping)
    process_split('valid', class_mapping)
    process_split('test', class_mapping)
    
    create_data_yaml(class_mapping)
    print("Conversion complete.")

if __name__ == '__main__':
    main()
