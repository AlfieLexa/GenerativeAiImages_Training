import torch
import torch.nn as nn
from PIL import Image
import os
import argparse
import time
from enhanced_train_gan import EnhancedGenerator, setup_cuda_optimization

class BatchImageGenerator:
    """Batch image generator optimized for RTX 3050"""
    
    def __init__(self, model_path="enhanced_gan_checkpoint.pth"):
        self.device = setup_cuda_optimization()
        self.generator = None
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load the trained generator model"""
        if os.path.exists(model_path):
            self.generator = EnhancedGenerator(256, 3).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.generator.eval()
            print(f"✅ Model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"Model file {model_path} not found!")
    
    def generate_batch(self, num_images, output_dir="batch_generated", 
                      batch_size=8, style_factor=1.0, seed=None):
        """Generate a batch of images"""
        
        if seed is not None:
            torch.manual_seed(seed)
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🎨 Generating {num_images} images...")
        print(f"📁 Output directory: {output_dir}")
        print(f"🔢 Batch size: {batch_size}")
        print(f"🎭 Style factor: {style_factor}")
        
        start_time = time.time()
        generated_count = 0
        
        with torch.no_grad():
            for i in range(0, num_images, batch_size):
                current_batch_size = min(batch_size, num_images - i)
                
                # Generate noise
                noise = torch.randn(current_batch_size, 256, 1, 1, device=self.device) * style_factor
                
                # Generate images
                fake_images = self.generator(noise)
                fake_images = fake_images * 0.5 + 0.5
                fake_images = torch.clamp(fake_images, 0, 1)
                
                # Save images
                for j in range(current_batch_size):
                    img_np = fake_images[j].permute(1, 2, 0).cpu().numpy()
                    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                    
                    filename = f"generated_{generated_count+1:05d}.png"
                    filepath = os.path.join(output_dir, filename)
                    img_pil.save(filepath)
                    
                    generated_count += 1
                
                # Progress update
                progress = (generated_count / num_images) * 100
                elapsed = time.time() - start_time
                eta = (elapsed / generated_count) * (num_images - generated_count)
                
                print(f"Progress: {generated_count}/{num_images} ({progress:.1f}%) "
                      f"- ETA: {eta:.1f}s")
                
                # Memory cleanup
                if i % (batch_size * 4) == 0:
                    torch.cuda.empty_cache()
        
        total_time = time.time() - start_time
        print(f"✅ Generated {generated_count} images in {total_time:.1f}s")
        print(f"⚡ Average: {total_time/generated_count:.3f}s per image")
        
        return output_dir
    
    def generate_with_seeds(self, seeds, output_dir="seeded_generated"):
        """Generate images with specific seeds"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🎯 Generating {len(seeds)} images with specific seeds...")
        
        with torch.no_grad():
            for i, seed in enumerate(seeds):
                torch.manual_seed(seed)
                
                noise = torch.randn(1, 256, 1, 1, device=self.device)
                fake_image = self.generator(noise)
                fake_image = fake_image * 0.5 + 0.5
                fake_image = torch.clamp(fake_image, 0, 1)
                
                img_np = fake_image[0].permute(1, 2, 0).cpu().numpy()
                img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                
                filename = f"seed_{seed:08d}.png"
                filepath = os.path.join(output_dir, filename)
                img_pil.save(filepath)
                
                print(f"Generated image {i+1}/{len(seeds)} with seed {seed}")
        
        print(f"✅ All seeded images saved to {output_dir}")
    
    def generate_style_variations(self, base_seed, num_variations=10, 
                                 style_range=(0.5, 2.0), output_dir="style_variations"):
        """Generate variations of the same seed with different style factors"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🎨 Generating {num_variations} style variations for seed {base_seed}")
        
        style_factors = torch.linspace(style_range[0], style_range[1], num_variations)
        
        with torch.no_grad():
            for i, style_factor in enumerate(style_factors):
                torch.manual_seed(base_seed)
                
                noise = torch.randn(1, 256, 1, 1, device=self.device) * style_factor.item()
                fake_image = self.generator(noise)
                fake_image = fake_image * 0.5 + 0.5
                fake_image = torch.clamp(fake_image, 0, 1)
                
                img_np = fake_image[0].permute(1, 2, 0).cpu().numpy()
                img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                
                filename = f"seed_{base_seed}_style_{style_factor:.2f}.png"
                filepath = os.path.join(output_dir, filename)
                img_pil.save(filepath)
                
                print(f"Generated variation {i+1}/{num_variations} (style: {style_factor:.2f})")
        
        print(f"✅ Style variations saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Batch Image Generator for Enhanced GAN")
    parser.add_argument("--num_images", type=int, default=50, help="Number of images to generate")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for generation")
    parser.add_argument("--output_dir", type=str, default="batch_generated", help="Output directory")
    parser.add_argument("--style_factor", type=float, default=1.0, help="Style influence factor")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--model_path", type=str, default="enhanced_gan_checkpoint.pth", help="Model checkpoint path")
    parser.add_argument("--mode", type=str, default="batch", choices=["batch", "seeds", "variations"], 
                       help="Generation mode")
    parser.add_argument("--seeds", type=int, nargs="+", help="List of seeds for seed mode")
    parser.add_argument("--base_seed", type=int, default=42, help="Base seed for variations mode")
    parser.add_argument("--num_variations", type=int, default=10, help="Number of variations")
    
    args = parser.parse_args()
    
    try:
        generator = BatchImageGenerator(args.model_path)
        
        if args.mode == "batch":
            generator.generate_batch(
                num_images=args.num_images,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                style_factor=args.style_factor,
                seed=args.seed
            )
        elif args.mode == "seeds":
            if not args.seeds:
                print("❌ Please provide seeds with --seeds argument")
                return
            generator.generate_with_seeds(args.seeds, args.output_dir)
        elif args.mode == "variations":
            generator.generate_style_variations(
                base_seed=args.base_seed,
                num_variations=args.num_variations,
                output_dir=args.output_dir
            )
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
