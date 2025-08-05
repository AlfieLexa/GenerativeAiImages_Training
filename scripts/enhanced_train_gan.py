import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import random
from torch.cuda.amp import autocast, GradScaler
import time

# CUDA Optimization for RTX 3050
def setup_cuda_optimization():
    """Optimize CUDA settings for RTX 3050"""
    if torch.cuda.is_available():
        # Enable optimized attention for RTX 30 series
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.enabled = True
        
        # Set memory fraction to prevent OOM on RTX 3050 (8GB VRAM)
        torch.cuda.set_per_process_memory_fraction(0.85)
        
        # Enable TensorFloat-32 for RTX 30 series performance boost
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        device = torch.device("cuda")
        print(f"🚀 CUDA Optimized for: {torch.cuda.get_device_name(0)}")
        print(f"💾 Available VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"⚡ TensorFloat-32 enabled for faster training")
        
        # Clear cache
        torch.cuda.empty_cache()
        
        return device
    else:
        print("❌ CUDA not available, using CPU")
        return torch.device("cpu")

# Enhanced hyperparameters for better quality
BATCH_SIZE = 32  # Reduced for RTX 3050 memory
IMAGE_SIZE = 128  # Higher resolution for better quality
CHANNELS = 3
Z_DIM = 256  # Larger latent space for more diversity
LEARNING_RATE = 0.0001  # Lower learning rate for stability
BETA1 = 0.5
BETA2 = 0.999
NUM_EPOCHS = 100
SAVE_INTERVAL = 5

class SpectralNorm(nn.Module):
    """Spectral Normalization for better training stability"""
    def __init__(self, module, name='weight', power_iterations=1):
        super(SpectralNorm, self).__init__()
        self.module = module
        self.name = name
        self.power_iterations = power_iterations
        if not self._made_params():
            self._make_params()

    def _update_u_v(self):
        u = getattr(self.module, self.name + "_u")
        v = getattr(self.module, self.name + "_v")
        w = getattr(self.module, self.name + "_bar")

        height = w.data.shape[0]
        for _ in range(self.power_iterations):
            v.data = nn.functional.normalize(torch.mv(torch.t(w.view(height,-1).data), u.data))
            u.data = nn.functional.normalize(torch.mv(w.view(height,-1).data, v.data))

        sigma = u.dot(w.view(height, -1).mv(v))
        setattr(self.module, self.name, w / sigma.expand_as(w))

    def _made_params(self):
        try:
            u = getattr(self.module, self.name + "_u")
            v = getattr(self.module, self.name + "_v")
            w = getattr(self.module, self.name + "_bar")
            return True
        except AttributeError:
            return False

    def _make_params(self):
        w = getattr(self.module, self.name)

        height = w.data.shape[0]
        width = w.view(height, -1).data.shape[1]

        u = nn.Parameter(w.data.new(height).normal_(0, 1), requires_grad=False)
        v = nn.Parameter(w.data.new(width).normal_(0, 1), requires_grad=False)
        u.data = nn.functional.normalize(u.data)
        v.data = nn.functional.normalize(v.data)
        w_bar = nn.Parameter(w.data)

        del self.module._parameters[self.name]

        self.module.register_parameter(self.name + "_u", u)
        self.module.register_parameter(self.name + "_v", v)
        self.module.register_parameter(self.name + "_bar", w_bar)

    def forward(self, *args):
        self._update_u_v()
        return self.module.forward(*args)

class SelfAttention(nn.Module):
    """Self-attention mechanism for better image coherence"""
    def __init__(self, in_dim):
        super(SelfAttention, self).__init__()
        self.chanel_in = in_dim
        
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        m_batchsize, C, width, height = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)
        
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, width, height)
        
        out = self.gamma*out + x
        return out

class EnhancedGenerator(nn.Module):
    """Enhanced Generator with self-attention and spectral normalization"""
    def __init__(self, z_dim=256, channels=3, features_g=64):
        super(EnhancedGenerator, self).__init__()
        
        # Initial dense layer
        self.initial = nn.Sequential(
            SpectralNorm(nn.ConvTranspose2d(z_dim, features_g * 16, 4, 1, 0, bias=False)),
            nn.BatchNorm2d(features_g * 16),
            nn.ReLU(True)
        )
        
        # Upsampling blocks
        self.up1 = self._make_layer(features_g * 16, features_g * 8, 4, 2, 1)  # 8x8
        self.up2 = self._make_layer(features_g * 8, features_g * 4, 4, 2, 1)   # 16x16
        self.attention1 = SelfAttention(features_g * 4)  # Add attention at 16x16
        self.up3 = self._make_layer(features_g * 4, features_g * 2, 4, 2, 1)   # 32x32
        self.up4 = self._make_layer(features_g * 2, features_g, 4, 2, 1)       # 64x64
        self.attention2 = SelfAttention(features_g)      # Add attention at 64x64
        self.up5 = self._make_layer(features_g, features_g//2, 4, 2, 1)        # 128x128
        
        # Final output layer
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features_g//2, channels, 3, 1, 1, bias=False),
            nn.Tanh()
        )
        
    def _make_layer(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            SpectralNorm(nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )
    
    def forward(self, x):
        x = self.initial(x)      # 4x4
        x = self.up1(x)          # 8x8
        x = self.up2(x)          # 16x16
        x = self.attention1(x)   # Self-attention
        x = self.up3(x)          # 32x32
        x = self.up4(x)          # 64x64
        x = self.attention2(x)   # Self-attention
        x = self.up5(x)          # 128x128
        x = self.final(x)
        return x

class EnhancedDiscriminator(nn.Module):
    """Enhanced Discriminator with self-attention and spectral normalization"""
    def __init__(self, channels=3, features_d=64):
        super(EnhancedDiscriminator, self).__init__()
        
        # Initial layer (no batch norm)
        self.initial = nn.Sequential(
            SpectralNorm(nn.Conv2d(channels, features_d, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Downsampling blocks
        self.down1 = self._make_layer(features_d, features_d * 2, 4, 2, 1)      # 64x64
        self.attention1 = SelfAttention(features_d * 2)
        self.down2 = self._make_layer(features_d * 2, features_d * 4, 4, 2, 1)  # 32x32
        self.down3 = self._make_layer(features_d * 4, features_d * 8, 4, 2, 1)  # 16x16
        self.attention2 = SelfAttention(features_d * 8)
        self.down4 = self._make_layer(features_d * 8, features_d * 16, 4, 2, 1) # 8x8
        self.down5 = self._make_layer(features_d * 16, features_d * 32, 4, 2, 1) # 4x4
        
        # Final classification layer
        self.final = SpectralNorm(nn.Conv2d(features_d * 32, 1, 4, 1, 0, bias=False))
        
    def _make_layer(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            SpectralNorm(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def forward(self, x):
        x = self.initial(x)      # 64x64
        x = self.down1(x)        # 32x32
        x = self.attention1(x)   # Self-attention
        x = self.down2(x)        # 16x16
        x = self.down3(x)        # 8x8
        x = self.attention2(x)   # Self-attention
        x = self.down4(x)        # 4x4
        x = self.down5(x)        # 2x2
        x = self.final(x)        # 1x1
        return torch.sigmoid(x.view(-1))

def create_diverse_dataset():
    """Create a diverse dataset with different types of beautiful images"""
    print("🎨 Creating diverse high-quality dataset...")
    os.makedirs("enhanced_data", exist_ok=True)
    
    image_types = ['landscape', 'abstract', 'portrait', 'nature', 'geometric', 'cosmic']
    
    for i in range(2000):  # More diverse training data
        img_type = random.choice(image_types)
        img = create_image_by_type(img_type, i)
        img.save(f"enhanced_data/image_{i:04d}_{img_type}.png")
        
        if i % 200 == 0:
            print(f"Generated {i}/2000 images...")
    
    print("✅ Enhanced dataset created!")

def create_image_by_type(img_type, seed):
    """Create different types of beautiful images"""
    np.random.seed(seed)
    random.seed(seed)
    
    img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    if img_type == 'landscape':
        return create_landscape(img, draw)
    elif img_type == 'abstract':
        return create_abstract_art(img, draw)
    elif img_type == 'portrait':
        return create_portrait_style(img, draw)
    elif img_type == 'nature':
        return create_nature_scene(img, draw)
    elif img_type == 'geometric':
        return create_geometric_art(img, draw)
    elif img_type == 'cosmic':
        return create_cosmic_scene(img, draw)
    
    return img

def create_landscape(img, draw):
    """Create landscape-style images"""
    # Sky gradient
    for y in range(IMAGE_SIZE // 2):
        sky_color = (
            int(135 + (255-135) * (1 - y/(IMAGE_SIZE//2))),  # Blue to light blue
            int(206 + (255-206) * (1 - y/(IMAGE_SIZE//2))),  # Light blue
            int(235 + (255-235) * (1 - y/(IMAGE_SIZE//2)))   # Almost white
        )
        draw.line([(0, y), (IMAGE_SIZE, y)], fill=sky_color)
    
    # Mountains
    mountain_points = []
    for x in range(0, IMAGE_SIZE, 10):
        height = IMAGE_SIZE//2 + random.randint(-20, 20)
        mountain_points.extend([x, height])
    mountain_points.extend([IMAGE_SIZE, IMAGE_SIZE, 0, IMAGE_SIZE])
    
    draw.polygon(mountain_points, fill=(34, 139, 34))  # Forest green
    
    # Add some trees
    for _ in range(random.randint(5, 15)):
        x = random.randint(0, IMAGE_SIZE)
        y = random.randint(IMAGE_SIZE//2, IMAGE_SIZE-20)
        tree_color = (random.randint(20, 60), random.randint(100, 150), random.randint(20, 60))
        draw.ellipse([x-5, y-15, x+5, y+5], fill=tree_color)
    
    # Apply blur for realism
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    return img

def create_abstract_art(img, draw):
    """Create abstract art with flowing shapes"""
    # Colorful background
    bg_colors = [(255, 100, 150), (100, 150, 255), (150, 255, 100), (255, 200, 100)]
    bg_color = random.choice(bg_colors)
    
    # Create gradient background
    for y in range(IMAGE_SIZE):
        color_shift = int(50 * np.sin(y * 0.05))
        color = (
            max(0, min(255, bg_color[0] + color_shift)),
            max(0, min(255, bg_color[1] + color_shift)),
            max(0, min(255, bg_color[2] + color_shift))
        )
        draw.line([(0, y), (IMAGE_SIZE, y)], fill=color)
    
    # Add flowing shapes
    for _ in range(random.randint(3, 8)):
        color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        
        # Create bezier-like curves
        points = []
        for i in range(20):
            angle = i * 0.3
            radius = random.randint(20, 60)
            x = IMAGE_SIZE//2 + int(radius * np.cos(angle)) + random.randint(-30, 30)
            y = IMAGE_SIZE//2 + int(radius * np.sin(angle)) + random.randint(-30, 30)
            points.append((max(0, min(IMAGE_SIZE, x)), max(0, min(IMAGE_SIZE, y))))
        
        if len(points) > 2:
            draw.polygon(points, fill=color)
    
    return img

def create_portrait_style(img, draw):
    """Create portrait-style images with face-like features"""
    # Skin tone background
    skin_tones = [(255, 220, 177), (241, 194, 125), (224, 172, 105), (198, 134, 66)]
    skin_color = random.choice(skin_tones)
    
    # Face oval
    face_margin = IMAGE_SIZE // 6
    draw.ellipse([face_margin, face_margin, IMAGE_SIZE-face_margin, IMAGE_SIZE-face_margin], 
                fill=skin_color)
    
    # Eyes
    eye_y = IMAGE_SIZE // 3
    eye_size = IMAGE_SIZE // 20
    left_eye_x = IMAGE_SIZE // 3
    right_eye_x = 2 * IMAGE_SIZE // 3
    
    # Eye whites
    draw.ellipse([left_eye_x-eye_size, eye_y-eye_size//2, left_eye_x+eye_size, eye_y+eye_size//2], 
                fill=(255, 255, 255))
    draw.ellipse([right_eye_x-eye_size, eye_y-eye_size//2, right_eye_x+eye_size, eye_y+eye_size//2], 
                fill=(255, 255, 255))
    
    # Pupils
    pupil_colors = [(139, 69, 19), (34, 139, 34), (70, 130, 180), (128, 128, 128)]
    pupil_color = random.choice(pupil_colors)
    draw.ellipse([left_eye_x-eye_size//2, eye_y-eye_size//3, left_eye_x+eye_size//2, eye_y+eye_size//3], 
                fill=pupil_color)
    draw.ellipse([right_eye_x-eye_size//2, eye_y-eye_size//3, right_eye_x+eye_size//2, eye_y+eye_size//3], 
                fill=pupil_color)
    
    # Nose
    nose_x = IMAGE_SIZE // 2
    nose_y = IMAGE_SIZE // 2
    draw.ellipse([nose_x-3, nose_y-8, nose_x+3, nose_y+2], fill=skin_color)
    
    # Mouth
    mouth_y = 2 * IMAGE_SIZE // 3
    mouth_colors = [(220, 20, 60), (255, 105, 180), (205, 92, 92)]
    mouth_color = random.choice(mouth_colors)
    draw.ellipse([IMAGE_SIZE//2-15, mouth_y-5, IMAGE_SIZE//2+15, mouth_y+5], fill=mouth_color)
    
    # Hair
    hair_colors = [(139, 69, 19), (0, 0, 0), (255, 215, 0), (165, 42, 42)]
    hair_color = random.choice(hair_colors)
    draw.ellipse([face_margin-10, face_margin-20, IMAGE_SIZE-face_margin+10, IMAGE_SIZE//2], fill=hair_color)
    
    return img

def create_nature_scene(img, draw):
    """Create nature scenes with flowers and plants"""
    # Green background
    bg_green = (34, 139, 34)
    img.paste(bg_green, (0, 0, IMAGE_SIZE, IMAGE_SIZE))
    
    # Add flowers
    flower_colors = [(255, 20, 147), (255, 165, 0), (255, 255, 0), (138, 43, 226), (255, 69, 0)]
    
    for _ in range(random.randint(8, 15)):
        x = random.randint(10, IMAGE_SIZE-10)
        y = random.randint(10, IMAGE_SIZE-10)
        flower_color = random.choice(flower_colors)
        petal_size = random.randint(8, 15)
        
        # Draw flower petals
        for angle in range(0, 360, 60):
            petal_x = x + int(petal_size * np.cos(np.radians(angle)))
            petal_y = y + int(petal_size * np.sin(np.radians(angle)))
            draw.ellipse([petal_x-5, petal_y-5, petal_x+5, petal_y+5], fill=flower_color)
        
        # Flower center
        draw.ellipse([x-3, y-3, x+3, y+3], fill=(255, 255, 0))
    
    # Add leaves
    for _ in range(random.randint(10, 20)):
        x = random.randint(0, IMAGE_SIZE)
        y = random.randint(0, IMAGE_SIZE)
        leaf_color = (random.randint(20, 100), random.randint(120, 200), random.randint(20, 100))
        draw.ellipse([x-8, y-4, x+8, y+4], fill=leaf_color)
    
    return img

def create_geometric_art(img, draw):
    """Create geometric art with patterns"""
    # Colorful background
    bg_colors = [(255, 182, 193), (173, 216, 230), (144, 238, 144), (255, 218, 185)]
    bg_color = random.choice(bg_colors)
    img.paste(bg_color, (0, 0, IMAGE_SIZE, IMAGE_SIZE))
    
    # Add geometric shapes
    shapes = ['rectangle', 'ellipse', 'triangle', 'polygon']
    
    for _ in range(random.randint(5, 12)):
        shape = random.choice(shapes)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        
        if shape == 'rectangle':
            x1, y1 = random.randint(0, IMAGE_SIZE//2), random.randint(0, IMAGE_SIZE//2)
            x2, y2 = x1 + random.randint(20, 60), y1 + random.randint(20, 60)
            draw.rectangle([x1, y1, x2, y2], fill=color)
            
        elif shape == 'ellipse':
            x, y = random.randint(20, IMAGE_SIZE-20), random.randint(20, IMAGE_SIZE-20)
            r = random.randint(10, 30)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=color)
            
        elif shape == 'triangle':
            points = [(random.randint(0, IMAGE_SIZE), random.randint(0, IMAGE_SIZE)) for _ in range(3)]
            draw.polygon(points, fill=color)
    
    return img

def create_cosmic_scene(img, draw):
    """Create cosmic/space scenes"""
    # Dark space background
    img.paste((10, 10, 30), (0, 0, IMAGE_SIZE, IMAGE_SIZE))
    
    # Add stars
    for _ in range(random.randint(50, 100)):
        x, y = random.randint(0, IMAGE_SIZE), random.randint(0, IMAGE_SIZE)
        star_color = (random.randint(200, 255), random.randint(200, 255), random.randint(200, 255))
        size = random.randint(1, 3)
        draw.ellipse([x-size, y-size, x+size, y+size], fill=star_color)
    
    # Add nebula-like colors
    for _ in range(random.randint(3, 6)):
        x, y = random.randint(0, IMAGE_SIZE), random.randint(0, IMAGE_SIZE)
        nebula_colors = [(138, 43, 226), (255, 20, 147), (0, 191, 255), (50, 205, 50)]
        nebula_color = random.choice(nebula_colors)
        size = random.randint(20, 50)
        
        # Create nebula effect with multiple overlapping circles
        for i in range(5):
            alpha_size = size - i*5
            if alpha_size > 0:
                draw.ellipse([x-alpha_size, y-alpha_size, x+alpha_size, y+alpha_size], 
                           fill=nebula_color)
    
    # Add planets
    for _ in range(random.randint(1, 3)):
        x, y = random.randint(30, IMAGE_SIZE-30), random.randint(30, IMAGE_SIZE-30)
        planet_colors = [(255, 140, 0), (220, 20, 60), (30, 144, 255), (255, 215, 0)]
        planet_color = random.choice(planet_colors)
        radius = random.randint(15, 35)
        draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=planet_color)
    
    return img

class EnhancedDataset(torch.utils.data.Dataset):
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

def train_enhanced_gan():
    """Train the enhanced GAN with CUDA optimization"""
    device = setup_cuda_optimization()
    
    # Create enhanced dataset
    if not os.path.exists("enhanced_data") or len(os.listdir("enhanced_data")) < 100:
        create_diverse_dataset()
    
    # Enhanced data preprocessing with augmentation
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    # Load dataset
    dataset = EnhancedDataset("enhanced_data", transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=4, pin_memory=True, persistent_workers=True)
    
    # Initialize enhanced models
    generator = EnhancedGenerator(Z_DIM, CHANNELS).to(device)
    discriminator = EnhancedDiscriminator(CHANNELS).to(device)
    
    # Initialize weights
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    
    # Optimizers with different learning rates
    opt_gen = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(BETA1, BETA2))
    opt_disc = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE * 4, betas=(BETA1, BETA2))
    
    # Learning rate schedulers
    scheduler_gen = optim.lr_scheduler.ExponentialLR(opt_gen, gamma=0.99)
    scheduler_disc = optim.lr_scheduler.ExponentialLR(opt_disc, gamma=0.99)
    
    # Loss functions
    criterion = nn.BCELoss()
    
    # Mixed precision training for RTX 3050
    scaler = GradScaler()
    
    # Fixed noise for visualization
    fixed_noise = torch.randn(16, Z_DIM, 1, 1).to(device)
    
    # Training metrics
    gen_losses = []
    disc_losses = []
    
    print("🚀 Starting enhanced training...")
    start_time = time.time()
    
    generator.train()
    discriminator.train()
    
    for epoch in range(NUM_EPOCHS):
        epoch_gen_loss = 0
        epoch_disc_loss = 0
        
        for batch_idx, real in enumerate(dataloader):
            real = real.to(device, non_blocking=True)
            batch_size = real.shape[0]
            
            # Train Discriminator with mixed precision
            discriminator.zero_grad()
            
            with autocast():
                # Real images
                label_real = torch.ones(batch_size, device=device) * 0.9  # Label smoothing
                output_real = discriminator(real)
                loss_disc_real = criterion(output_real, label_real)
                
                # Fake images
                noise = torch.randn(batch_size, Z_DIM, 1, 1, device=device)
                fake = generator(noise)
                label_fake = torch.zeros(batch_size, device=device) + 0.1  # Label smoothing
                output_fake = discriminator(fake.detach())
                loss_disc_fake = criterion(output_fake, label_fake)
                
                loss_disc = (loss_disc_real + loss_disc_fake) / 2
            
            scaler.scale(loss_disc).backward()
            scaler.step(opt_disc)
            
            # Train Generator with mixed precision
            generator.zero_grad()
            
            with autocast():
                output = discriminator(fake)
                loss_gen = criterion(output, torch.ones(batch_size, device=device))
            
            scaler.scale(loss_gen).backward()
            scaler.step(opt_gen)
            scaler.update()
            
            epoch_gen_loss += loss_gen.item()
            epoch_disc_loss += loss_disc.item()
            
            if batch_idx % 20 == 0:
                elapsed = time.time() - start_time
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] Batch [{batch_idx}/{len(dataloader)}] "
                      f"Loss D: {loss_disc:.4f}, Loss G: {loss_gen:.4f} "
                      f"Time: {elapsed:.1f}s")
        
        # Update learning rates
        scheduler_gen.step()
        scheduler_disc.step()
        
        # Record losses
        gen_losses.append(epoch_gen_loss / len(dataloader))
        disc_losses.append(epoch_disc_loss / len(dataloader))
        
        # Generate sample images
        if epoch % SAVE_INTERVAL == 0:
            with torch.no_grad():
                fake_samples = generator(fixed_noise)
                save_enhanced_samples(fake_samples, epoch)
        
        # Memory cleanup
        if epoch % 10 == 0:
            torch.cuda.empty_cache()
    
    # Save models
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'gen_optimizer_state_dict': opt_gen.state_dict(),
        'disc_optimizer_state_dict': opt_disc.state_dict(),
        'gen_losses': gen_losses,
        'disc_losses': disc_losses,
        'epoch': NUM_EPOCHS
    }, "enhanced_gan_checkpoint.pth")
    
    print("✅ Enhanced training completed! Models saved.")
    
    # Plot training curves
    plot_training_curves(gen_losses, disc_losses)

def save_enhanced_samples(tensor, epoch):
    """Save enhanced generated images"""
    os.makedirs("enhanced_samples", exist_ok=True)
    
    # Denormalize
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    
    # Create grid
    grid = torchvision.utils.make_grid(tensor, nrow=4, padding=4)
    
    # Convert to PIL and save
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_img = Image.fromarray((grid_np * 255).astype(np.uint8))
    grid_img.save(f"enhanced_samples/epoch_{epoch:03d}.png")
    print(f"✨ Enhanced samples saved for epoch {epoch}")

def plot_training_curves(gen_losses, disc_losses):
    """Plot training loss curves"""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(gen_losses, label='Generator Loss', color='blue')
    plt.plot(disc_losses, label='Discriminator Loss', color='red')
    plt.title('Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(np.convolve(gen_losses, np.ones(10)/10, mode='valid'), label='Generator (Smoothed)', color='blue')
    plt.plot(np.convolve(disc_losses, np.ones(10)/10, mode='valid'), label='Discriminator (Smoothed)', color='red')
    plt.title('Smoothed Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Training curves saved as 'training_curves.png'")

def generate_enhanced_images(num_images=25, image_types=None):
    """Generate enhanced images using trained model"""
    device = setup_cuda_optimization()
    
    if not os.path.exists("enhanced_gan_checkpoint.pth"):
        print("❌ No trained model found. Please train the model first.")
        return
    
    # Load trained generator
    generator = EnhancedGenerator(Z_DIM, CHANNELS).to(device)
    checkpoint = torch.load("enhanced_gan_checkpoint.pth", map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    
    print(f"🎨 Generating {num_images} enhanced images...")
    
    with torch.no_grad():
        # Generate images in batches to avoid memory issues
        batch_size = min(16, num_images)
        all_images = []
        
        for i in range(0, num_images, batch_size):
            current_batch_size = min(batch_size, num_images - i)
            noise = torch.randn(current_batch_size, Z_DIM, 1, 1, device=device)
            
            fake_images = generator(noise)
            fake_images = fake_images * 0.5 + 0.5
            fake_images = torch.clamp(fake_images, 0, 1)
            
            # Save individual images
            os.makedirs("enhanced_generated", exist_ok=True)
            for j, img in enumerate(fake_images):
                img_np = img.permute(1, 2, 0).cpu().numpy()
                img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                img_pil.save(f"enhanced_generated/enhanced_{i+j:03d}.png")
                all_images.append(img_pil)
        
        # Create final grid
        if len(all_images) >= 16:
            grid_images = all_images[:25]  # Take first 25 for 5x5 grid
            create_enhanced_grid(grid_images)
        
        print(f"✅ Generated {len(all_images)} enhanced images!")
        
        # Clear GPU memory
        torch.cuda.empty_cache()

def create_enhanced_grid(images):
    """Create an enhanced grid of generated images"""
    grid_size = 5  # 5x5 grid
    img_size = IMAGE_SIZE
    
    # Create large canvas
    canvas_size = grid_size * img_size + (grid_size + 1) * 10  # 10px padding
    canvas = Image.new('RGB', (canvas_size, canvas_size), (255, 255, 255))
    
    for i, img in enumerate(images[:25]):
        if i >= 25:
            break
            
        row = i // grid_size
        col = i % grid_size
        
        x = col * (img_size + 10) + 10
        y = row * (img_size + 10) + 10
        
        canvas.paste(img, (x, y))
    
    canvas.save("enhanced_generated/enhanced_grid.png")
    print("🖼️ Enhanced grid saved as 'enhanced_generated/enhanced_grid.png'")

if __name__ == "__main__":
    print("🎨 Enhanced Image Generation AI with CUDA Optimization")
    print("=" * 60)
    print(f"🖥️ Target Resolution: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"🧠 Latent Dimension: {Z_DIM}")
    print(f"📊 Batch Size: {BATCH_SIZE} (Optimized for RTX 3050)")
    print(f"🔄 Training Epochs: {NUM_EPOCHS}")
    print("=" * 60)
    
    # Train the enhanced GAN
    train_enhanced_gan()
    
    # Generate final enhanced images
    print("\n🎨 Generating final enhanced images...")
    generate_enhanced_images(25)
    
    print("\n✅ Enhanced training complete!")
    print("📁 Check these folders for results:")
    print("   - enhanced_samples/ (training progress)")
    print("   - enhanced_generated/ (final images)")
    print("   - training_curves.png (loss visualization)")
