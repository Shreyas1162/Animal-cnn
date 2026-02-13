"""
Prepare dataset for CNN classification from COCO format
This script organizes images into class folders based on COCO annotations
"""

import os
import json
import shutil
from collections import defaultdict

BASE_DIR = r'c:\CNN'

def prepare_dataset_from_coco(split='train'):
    """Prepare dataset by organizing images into class folders"""
    
    split_dir = os.path.join(BASE_DIR, split)
    annotations_file = os.path.join(split_dir, '_annotations.coco.json')
    
    if not os.path.exists(annotations_file):
        print(f"No annotations file found for {split}")
        return
    
    # Load annotations
    with open(annotations_file, 'r') as f:
        coco_data = json.load(f)
    
    # Get categories
    categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
    print(f"\n{split.upper()} - Categories found: {categories}")
    
    # Map images to their annotations
    image_id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
    image_annotations = defaultdict(list)
    
    for ann in coco_data['annotations']:
        image_id = ann['image_id']
        category_id = ann['category_id']
        image_annotations[image_id].append(category_id)
    
    # Create class directories
    output_dir = os.path.join(BASE_DIR, f'{split}_organized')
    os.makedirs(output_dir, exist_ok=True)
    
    # For simplicity, we'll create a binary classification: 
    # "dog" (contains dog) vs "no_dog" (only person or dogs-person)
    # But actually, let's use the main categories
    
    for cat_name in categories.values():
        cat_dir = os.path.join(output_dir, cat_name.replace('-', '_'))
        os.makedirs(cat_dir, exist_ok=True)
    
    # Organize images
    stats = defaultdict(int)
    
    for img_id, filename in image_id_to_filename.items():
        src_path = os.path.join(split_dir, filename)
        
        if not os.path.exists(src_path):
            continue
        
        # Get all categories for this image
        cats = image_annotations.get(img_id, [])
        
        if not cats:
            continue
        
        # Use the most specific category (highest id)
        # Or we can use the first category
        primary_cat = max(cats)  # Use the most specific category
        cat_name = categories[primary_cat].replace('-', '_')
        
        dst_path = os.path.join(output_dir, cat_name, filename)
        
        # Copy file
        shutil.copy2(src_path, dst_path)
        stats[cat_name] += 1
    
    print(f"\n{split.upper()} - Images organized:")
    for cat, count in stats.items():
        print(f"  {cat}: {count} images")
    
    return output_dir

# Prepare all splits
print("=" * 60)
print("Organizing Dataset from COCO Format")
print("=" * 60)

for split in ['train', 'valid', 'test']:
    prepare_dataset_from_coco(split)

print("\n" + "=" * 60)
print("Dataset organization complete!")
print("=" * 60)
print("\nNew directory structure:")
print("  c:\\CNN\\train_organized\\")
print("  c:\\CNN\\valid_organized\\")
print("  c:\\CNN\\test_organized\\")
