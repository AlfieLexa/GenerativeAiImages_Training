import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
BATCH_SIZE = 64
IMAGE_SIZE = 64
CHANNELS = 3
Z_DIM = 100
LEARNING_RATE = 0.0002
BETA1 = 0.5
NUM_EPOCHS = 50

class Generator(nn.Module):
    def __init__(self, z_dim=100, channels=3, features_g=64):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            # Input: N x z_dim x 1 x 1
            self._block(z_dim, features_g * 16, 4, 1, 0),  # 4x4
            self._block(features_g * 16, features_g * 8, 4, 2, 1),  # 8x8
            self._block(features_g * 8, features_g * 4, 4, 2, 1),  # 16x16
            self._block(features_g * 4, features_g * 2, 4, 2, 1),  # 32x32
            nn.ConvTranspose2d(features_g * 2, channels, 4, 2, 1),  # 64x64
            nn.Tanh()
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.net(x)

class Discriminator(nn.Module):
    def __init__(self, channels=3, features_d=64):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            # Input: N x channels x 64 x 64
            nn.Conv2d(channels, features_d, 4, 2, 1),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            self._block(features_d, features_d * 2, 4, 2, 1),  # 16x16
            self._block(features_d * 2, features_d * 4, 4, 2, 1),  # 8x8
            self._block(features_d * 4, features_d * 8, 4, 2, 1),  # 4x4
            nn.Conv2d(features_d * 8, 1, 4, 2, 0),  # 1x1
            nn.Sigmoid()
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def create_sample_dataset():
    """Create a sample dataset of colorful geometric patterns"""
    print("Creating sample dataset...")
    os.makedirs("sample_data", exist_ok=True)
    
    for i in range(1000):
        # Create colorful geometric patterns
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Random background color
        bg_color = np.random.randint(50, 200, 3)
        img[:, :] = bg_color
        
        # Add geometric shapes
        for _ in range(np.random.randint(3, 8)):
            shape_type = np.random.choice(['circle', 'rectangle', 'triangle'])
            color = np.random.randint(0, 255, 3)
            
            if shape_type == 'circle':
                center = (np.random.randint(10, 54), np.random.randint(10, 54))
                radius = np.random.randint(5, 15)
                y, x = np.ogrid[:64, :64]
                mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
                img[mask] = color
                
            elif shape_type == 'rectangle':
                x1, y1 = np.random.randint(0, 40), np.random.randint(0, 40)
                x2, y2 = x1 + np.random.randint(10, 24), y1 + np.random.randint(10, 24)
                img[y1:y2, x1:x2] = color
        
        # Add some noise for texture
        noise = np.random.randint(-20, 20, (64, 64, 3))
        img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
        
        Image.fromarray(img).save(f"sample_data/image_{i:04d}.png")
    
    print("Sample dataset created!")

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = [f for f in os.listdir(root_dir) if f.endswith('.png')]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image

def train_gan():
    # Create sample dataset if it doesn't exist
    if not os.path.exists("sample_data") or len(os.listdir("sample_data")) == 0:
        create_sample_dataset()
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    # Load dataset
    dataset = CustomDataset("sample_data", transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    # Initialize models
    generator = Generator(Z_DIM, CHANNELS).to(device)
    discriminator = Discriminator(CHANNELS).to(device)
    
    # Apply weight initialization
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    
    # Optimizers
    opt_gen = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    opt_disc = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Fixed noise for visualization
    fixed_noise = torch.randn(16, Z_DIM, 1, 1).to(device)
    
    # Training loop
    print("Starting training...")
    generator.train()
    discriminator.train()
    
    for epoch in range(NUM_EPOCHS):
        for batch_idx, real in enumerate(dataloader):
            real = real.to(device)
            batch_size = real.shape[0]
            
            # Train Discriminator
            discriminator.zero_grad()
            
            # Real images
            label_real = torch.ones(batch_size).to(device)
            output_real = discriminator(real)
            loss_disc_real = criterion(output_real, label_real)
            
            # Fake images
            noise = torch.randn(batch_size, Z_DIM, 1, 1).to(device)
            fake = generator(noise)
            label_fake = torch.zeros(batch_size).to(device)
            output_fake = discriminator(fake.detach())
            loss_disc_fake = criterion(output_fake, label_fake)
            
            loss_disc = (loss_disc_real + loss_disc_fake) / 2
            loss_disc.backward()
            opt_disc.step()
            
            # Train Generator
            generator.zero_grad()
            output = discriminator(fake)
            loss_gen = criterion(output, label_real)
            loss_gen.backward()
            opt_gen.step()
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch}/{NUM_EPOCHS}] Batch [{batch_idx}/{len(dataloader)}] "
                      f"Loss D: {loss_disc:.4f}, Loss G: {loss_gen:.4f}")
        
        # Generate sample images every 5 epochs
        if epoch % 5 == 0:
            with torch.no_grad():
                fake_samples = generator(fixed_noise)
                save_sample_images(fake_samples, epoch)
    
    # Save models
    torch.save(generator.state_dict(), "generator.pth")
    torch.save(discriminator.state_dict(), "discriminator.pth")
    print("Training completed! Models saved.")

def save_sample_images(tensor, epoch):
    """Save generated images as a grid"""
    os.makedirs("generated_samples", exist_ok=True)
    
    # Denormalize
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    
    # Create grid
    grid = torchvision.utils.make_grid(tensor, nrow=4, padding=2)
    
    # Convert to PIL and save
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_img = Image.fromarray((grid_np * 255).astype(np.uint8))
    grid_img.save(f"generated_samples/epoch_{epoch:03d}.png")
    print(f"Sample images saved for epoch {epoch}")

def generate_new_images(num_images=16):
    """Generate new images using trained model"""
    if not os.path.exists("generator.pth"):
        print("No trained model found. Please train the model first.")
        return
    
    # Load trained generator
    generator = Generator(Z_DIM, CHANNELS).to(device)
    generator.load_state_dict(torch.load("generator.pth", map_location=device))
    generator.eval()
    
    with torch.no_grad():
        noise = torch.randn(num_images, Z_DIM, 1, 1).to(device)
        fake_images = generator(noise)
        
        # Denormalize
        fake_images = fake_images * 0.5 + 0.5
        fake_images = torch.clamp(fake_images, 0, 1)
        
        # Save individual images
        os.makedirs("final_generated", exist_ok=True)
        for i, img in enumerate(fake_images):
            img_np = img.permute(1, 2, 0).cpu().numpy()
            img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
            img_pil.save(f"final_generated/generated_{i:03d}.png")
        
        # Create and save grid
        grid = torchvision.utils.make_grid(fake_images, nrow=4, padding=2)
        grid_np = grid.permute(1, 2, 0).cpu().numpy()
        grid_img = Image.fromarray((grid_np * 255).astype(np.uint8))
        grid_img.save("final_generated/generated_grid.png")
        
        print(f"Generated {num_images} new images!")

if __name__ == "__main__":
    print("🎨 Image Generation AI Training")
    print("=" * 40)
    
    # Train the GAN
    train_gan()
    
    # Generate final images
    print("\nGenerating final images...")
    generate_new_images(16)
    
    print("\n✅ Training complete! Check the 'generated_samples' and 'final_generated' folders for results.")
