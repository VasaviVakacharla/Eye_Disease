"""
STEP 1: Analyze Dataset for Class Imbalance
Shows class distribution and identifies the root cause of "cataract" bias
"""

import os
import numpy as np
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import json

print("=" * 80)
print("📊 DEEPEYE DATASET ANALYSIS - Class Distribution Check")
print("=" * 80)

CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
DATA_DIR = "./output_data"

def analyze_dataset(data_split="train"):
    """Analyze class distribution in training or validation set"""
    split_path = os.path.join(DATA_DIR, data_split)
    
    if not os.path.exists(split_path):
        print(f"❌ Dataset not found at {split_path}")
        return None
    
    print(f"\n{'='*80}")
    print(f"🔍 Analyzing {data_split.upper()} dataset")
    print(f"{'='*80}\n")
    
    class_counts = {}
    total_images = 0
    
    # Count images per class
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(split_path, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[class_name] = count
            total_images += count
            print(f"📁 {class_name:25} {count:5} images")
        else:
            print(f"⚠️  {class_name:25} FOLDER NOT FOUND")
            class_counts[class_name] = 0
    
    print(f"\n{'Total images:':<30} {total_images:5}")
    
    # Calculate percentages
    print(f"\n{'Class':<25} {'Count':>6} {'Percentage':>12} {'Visual':>20}")
    print("-" * 70)
    
    for class_name in CLASS_NAMES:
        count = class_counts[class_name]
        if total_images > 0:
            percentage = (count / total_images) * 100
            bar_length = int(percentage / 5)
            bar = "█" * bar_length
            print(f"{class_name:<25} {count:>6} {percentage:>11.1f}% {bar:>20}")
    
    return class_counts, total_images

def check_imbalance_severity(class_counts, total_images):
    """Assess severity of class imbalance"""
    print(f"\n{'='*80}")
    print("⚖️  CLASS IMBALANCE SEVERITY")
    print(f"{'='*80}\n")
    
    if total_images == 0:
        print("❌ No images found in dataset!")
        return
    
    percentages = {cls: (cnt / total_images) * 100 for cls, cnt in class_counts.items()}
    max_pct = max(percentages.values())
    min_pct = min([p for p in percentages.values() if p > 0])
    imbalance_ratio = max_pct / min_pct if min_pct > 0 else float('inf')
    
    print(f"Most common class:   {max([k for k, v in percentages.items() if v == max_pct]):20} {max_pct:6.1f}%")
    print(f"Least common class:  {min([k for k, v in percentages.items() if v == min_pct]):20} {min_pct:6.1f}%")
    print(f"Imbalance ratio:     {imbalance_ratio:6.1f}x")
    
    # Severity assessment
    if imbalance_ratio > 3:
        print(f"\n🚨 SEVERE IMBALANCE (ratio > 3x)")
        print("   ⚠️  This causes the model to be biased toward majority classes!")
        print("   ⚠️  Use class_weight='balanced' or SMOTE for resampling")
    elif imbalance_ratio > 2:
        print(f"\n⚠️  MODERATE IMBALANCE (ratio 2-3x)")
        print("   Consider using class weights or augmentation")
    else:
        print(f"\n✅ ACCEPTABLE BALANCE (ratio < 2x)")

def suggest_class_weights(class_counts, total_images):
    """Calculate recommended class weights"""
    print(f"\n{'='*80}")
    print("⚖️  RECOMMENDED CLASS WEIGHTS")
    print(f"{'='*80}\n")
    
    print("Add this to your training code:\n")
    print("# Method 1: Using class_weight='balanced'")
    print("model.fit(train_set, class_weight='balanced', ...)")
    print()
    
    print("# Method 2: Manual weights (copy these values)")
    class_weights = {}
    for class_name in CLASS_NAMES:
        count = class_counts[class_name]
        if count > 0:
            # Weight = total_samples / (num_classes * count_of_class)
            weight = total_images / (len(CLASS_NAMES) * count)
            class_weights[CLASS_NAMES.index(class_name)] = round(weight, 3)
    
    print("class_weights = {")
    for idx, (class_name, weight) in enumerate(zip(CLASS_NAMES, class_weights.values())):
        print(f"    {idx}: {weight},  # {class_name}")
    print("}")
    print("\nmodel.fit(train_set, class_weight=class_weights, ...)")
    
    return class_weights

def export_analysis_report(train_counts, train_total, val_counts, val_total):
    """Save analysis report to JSON"""
    report = {
        "timestamp": __import__('datetime').datetime.now().isoformat(),
        "train_split": {
            "total_images": train_total,
            "class_distribution": train_counts,
            "class_percentages": {k: round((v/train_total)*100, 2) for k, v in train_counts.items()} if train_total > 0 else {}
        },
        "val_split": {
            "total_images": val_total,
            "class_distribution": val_counts,
            "class_percentages": {k: round((v/val_total)*100, 2) for k, v in val_counts.items()} if val_total > 0 else {}
        }
    }
    
    with open("dataset_analysis_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print("\n✅ Report saved to: dataset_analysis_report.json")

# ============== MAIN ==============
print("\n")

# Analyze training set
train_counts, train_total = analyze_dataset("train")
print()

# Analyze validation set
val_counts, val_total = analyze_dataset("val")
print()

# Check imbalance severity
if train_counts:
    check_imbalance_severity(train_counts, train_total)
    
    # Show class weights
    class_weights = suggest_class_weights(train_counts, train_total)
    
    # Export report
    export_analysis_report(train_counts, train_total, val_counts, val_total)
    
    print(f"\n{'='*80}")
    print("✅ Analysis complete! Check the recommendations above.")
    print("="*80)
