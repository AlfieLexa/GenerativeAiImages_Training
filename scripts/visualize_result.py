import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import glob

def visualize_training_progress():
    """Visualize the training progress by showing generated samples over epochs"""
    sample_files = sorted(glob.glob("generated_samples/epoch_*.png"))
    
    if not sample_files:
        print("No training samples found. Please run the training first.")
        return
    
    # Show progression
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Training Progress: Generated Images Over Epochs", fontsize=16)
    
    # Select 6 evenly spaced epochs to show
    indices = np.linspace(0, len(sample_files)-1, 6, dtype=int)
    
    for i, idx in enumerate(indices):
        row, col = i // 3, i % 3
        img = Image.open(sample_files[idx])
        axes[row, col].imshow(img)
        axes[row, col].set_title(f"Epoch {idx * 5}")
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig("training_progress.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("Training progress visualization saved as 'training_progress.png'")

def show_final_results():
    """Display the final generated images"""
    if not os.path.exists("final_generated/generated_grid.png"):
        print("No final results found. Please run the training and generation first.")
        return
    
    # Load and display the final grid
    img = Image.open("final_generated/generated_grid.png")
    
    plt.figure(figsize=(12, 12))
    plt.imshow(img)
    plt.title("Final Generated Images", fontsize=16, pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("final_results_display.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("Final results displayed and saved as 'final_results_display.png'")

def compare_real_vs_fake():
    """Compare real training images with generated images"""
    # Load some real images
    real_files = glob.glob("sample_data/*.png")[:8]
    fake_files = glob.glob("final_generated/generated_*.png")[:8]
    
    if not real_files or not fake_files:
        print("Missing real or generated images for comparison.")
        return
    
    fig, axes = plt.subplots(2, 8, figsize=(20, 6))
    fig.suptitle("Real vs Generated Images Comparison", fontsize=16)
    
    # Show real images
    for i, file in enumerate(real_files):
        img = Image.open(file)
        axes[0, i].imshow(img)
        axes[0, i].set_title("Real" if i == 0 else "")
        axes[0, i].axis('off')
    
    # Show generated images
    for i, file in enumerate(fake_files):
        img = Image.open(file)
        axes[1, i].imshow(img)
        axes[1, i].set_title("Generated" if i == 0 else "")
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig("real_vs_generated_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("Comparison saved as 'real_vs_generated_comparison.png'")

def analyze_image_quality():
    """Analyze the quality and diversity of generated images"""
    fake_files = glob.glob("final_generated/generated_*.png")
    
    if not fake_files:
        print("No generated images found for analysis.")
        return
    
    print(f"\n📊 Image Quality Analysis")
    print("=" * 30)
    print(f"Total generated images: {len(fake_files)}")
    
    # Load images and analyze
    images = []
    for file in fake_files:
        img = np.array(Image.open(file))
        images.append(img)
    
    images = np.array(images)
    
    # Basic statistics
    print(f"Image dimensions: {images.shape[1:3]}")
    print(f"Color channels: {images.shape[3]}")
    print(f"Pixel value range: [{images.min()}, {images.max()}]")
    print(f"Mean pixel value: {images.mean():.2f}")
    print(f"Standard deviation: {images.std():.2f}")
    
    # Color distribution analysis
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ['Red', 'Green', 'Blue']
    
    for i in range(3):
        channel_data = images[:, :, :, i].flatten()
        axes[i].hist(channel_data, bins=50, alpha=0.7, color=colors[i].lower())
        axes[i].set_title(f"{colors[i]} Channel Distribution")
        axes[i].set_xlabel("Pixel Value")
        axes[i].set_ylabel("Frequency")
    
    plt.tight_layout()
    plt.savefig("color_distribution_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("Color distribution analysis saved as 'color_distribution_analysis.png'")

if __name__ == "__main__":
    print("🔍 Visualizing AI Training Results")
    print("=" * 40)
    
    # Run all visualizations
    visualize_training_progress()
    show_final_results()
    compare_real_vs_fake()
    analyze_image_quality()
    
    print("\n✅ All visualizations complete!")
