import torch
import torch.nn as nn
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import threading
import os
from enhanced_train_gan import EnhancedGenerator, setup_cuda_optimization

class EnhancedImageGeneratorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Enhanced AI Image Generator - RTX 3050 Optimized")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2b2b2b')
        
        # Initialize variables
        self.device = setup_cuda_optimization()
        self.generator = None
        self.current_images = []
        self.generation_thread = None
        
        # Load model
        self.load_model()
        
        # Create UI
        self.create_ui()
        
    def load_model(self):
        """Load the trained generator model"""
        try:
            if os.path.exists("enhanced_gan_checkpoint.pth"):
                self.generator = EnhancedGenerator(256, 3).to(self.device)
                checkpoint = torch.load("enhanced_gan_checkpoint.pth", map_location=self.device)
                self.generator.load_state_dict(checkpoint['generator_state_dict'])
                self.generator.eval()
                print("✅ Enhanced model loaded successfully!")
            else:
                messagebox.showerror("Error", "No trained model found! Please train the model first.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def create_ui(self):
        """Create the user interface"""
        # Main frame
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="🎨 Enhanced AI Image Generator", 
                              font=('Arial', 24, 'bold'), fg='#ffffff', bg='#2b2b2b')
        title_label.pack(pady=(0, 20))
        
        # Control panel
        control_frame = tk.Frame(main_frame, bg='#3b3b3b', relief=tk.RAISED, bd=2)
        control_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Generation controls
        gen_frame = tk.Frame(control_frame, bg='#3b3b3b')
        gen_frame.pack(fill=tk.X, padx=20, pady=20)
        
        # Number of images
        tk.Label(gen_frame, text="Number of Images:", font=('Arial', 12), 
                fg='#ffffff', bg='#3b3b3b').grid(row=0, column=0, sticky='w', padx=(0, 10))
        
        self.num_images_var = tk.StringVar(value="9")
        num_images_combo = ttk.Combobox(gen_frame, textvariable=self.num_images_var, 
                                       values=["1", "4", "9", "16", "25"], width=10)
        num_images_combo.grid(row=0, column=1, padx=(0, 20))
        
        # Image style
        tk.Label(gen_frame, text="Style Influence:", font=('Arial', 12), 
                fg='#ffffff', bg='#3b3b3b').grid(row=0, column=2, sticky='w', padx=(0, 10))
        
        self.style_var = tk.DoubleVar(value=1.0)
        style_scale = tk.Scale(gen_frame, from_=0.5, to=2.0, resolution=0.1, 
                              orient=tk.HORIZONTAL, variable=self.style_var,
                              bg='#3b3b3b', fg='#ffffff', highlightbackground='#3b3b3b')
        style_scale.grid(row=0, column=3, padx=(0, 20))
        
        # Seed control
        tk.Label(gen_frame, text="Seed (optional):", font=('Arial', 12), 
                fg='#ffffff', bg='#3b3b3b').grid(row=1, column=0, sticky='w', padx=(0, 10), pady=(10, 0))
        
        self.seed_var = tk.StringVar()
        seed_entry = tk.Entry(gen_frame, textvariable=self.seed_var, width=15)
        seed_entry.grid(row=1, column=1, pady=(10, 0))
        
        # Generate button
        self.generate_btn = tk.Button(gen_frame, text="🎨 Generate Images", 
                                     font=('Arial', 14, 'bold'), bg='#4CAF50', fg='white',
                                     command=self.generate_images, padx=20, pady=10)
        self.generate_btn.grid(row=1, column=2, columnspan=2, pady=(10, 0), padx=(20, 0))
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(control_frame, variable=self.progress_var, 
                                           maximum=100, length=400)
        self.progress_bar.pack(pady=(0, 10))
        
        # Status label
        self.status_var = tk.StringVar(value="Ready to generate images")
        status_label = tk.Label(control_frame, textvariable=self.status_var, 
                               font=('Arial', 10), fg='#cccccc', bg='#3b3b3b')
        status_label.pack(pady=(0, 10))
        
        # Image display area
        self.create_image_display(main_frame)
        
        # Action buttons
        self.create_action_buttons(main_frame)
    
    def create_image_display(self, parent):
        """Create the image display area"""
        display_frame = tk.Frame(parent, bg='#2b2b2b')
        display_frame.pack(fill=tk.BOTH, expand=True)
        
        # Canvas with scrollbar
        canvas_frame = tk.Frame(display_frame, bg='#2b2b2b')
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(canvas_frame, bg='#1b1b1b', highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='#1b1b1b')
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mouse wheel
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
    
    def create_action_buttons(self, parent):
        """Create action buttons"""
        action_frame = tk.Frame(parent, bg='#2b2b2b')
        action_frame.pack(fill=tk.X, pady=(20, 0))
        
        # Save all button
        save_all_btn = tk.Button(action_frame, text="💾 Save All Images", 
                                font=('Arial', 12), bg='#2196F3', fg='white',
                                command=self.save_all_images, padx=15, pady=5)
        save_all_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Clear button
        clear_btn = tk.Button(action_frame, text="🗑️ Clear All", 
                             font=('Arial', 12), bg='#f44336', fg='white',
                             command=self.clear_images, padx=15, pady=5)
        clear_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Interpolate button
        interpolate_btn = tk.Button(action_frame, text="🔄 Create Interpolation", 
                                   font=('Arial', 12), bg='#FF9800', fg='white',
                                   command=self.create_interpolation, padx=15, pady=5)
        interpolate_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # GPU info
        gpu_info = f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        gpu_label = tk.Label(action_frame, text=gpu_info, font=('Arial', 10), 
                            fg='#cccccc', bg='#2b2b2b')
        gpu_label.pack(side=tk.RIGHT)
    
    def _on_mousewheel(self, event):
        """Handle mouse wheel scrolling"""
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    def generate_images(self):
        """Generate images in a separate thread"""
        if self.generation_thread and self.generation_thread.is_alive():
            messagebox.showwarning("Warning", "Generation already in progress!")
            return
            
        if self.generator is None:
            messagebox.showerror("Error", "No model loaded!")
            return
        
        self.generation_thread = threading.Thread(target=self._generate_images_thread)
        self.generation_thread.daemon = True
        self.generation_thread.start()
    
    def _generate_images_thread(self):
        """Generate images in background thread"""
        try:
            # Update UI
            self.root.after(0, lambda: self.generate_btn.config(state='disabled'))
            self.root.after(0, lambda: self.status_var.set("Generating images..."))
            self.root.after(0, lambda: self.progress_var.set(0))
            
            # Get parameters
            num_images = int(self.num_images_var.get())
            style_influence = self.style_var.get()
            seed_text = self.seed_var.get().strip()
            
            # Set seed if provided
            if seed_text:
                try:
                    seed = int(seed_text)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                except ValueError:
                    pass
            
            # Generate images
            with torch.no_grad(): 
                    pass
            
            # Generate images
            with torch.no_grad():
                batch_size = min(8, num_images)  # Smaller batches for RTX 3050
                generated_images = []
                
                for i in range(0, num_images, batch_size):
                    current_batch = min(batch_size, num_images - i)
                    
                    # Create noise with style influence
                    noise = torch.randn(current_batch, 256, 1, 1, device=self.device) * style_influence
                    
                    # Generate batch
                    fake_images = self.generator(noise)
                    fake_images = fake_images * 0.5 + 0.5
                    fake_images = torch.clamp(fake_images, 0, 1)
                    
                    # Convert to PIL images
                    for j in range(current_batch):
                        img_np = fake_images[j].permute(1, 2, 0).cpu().numpy()
                        img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                        generated_images.append(img_pil)
                    
                    # Update progress
                    progress = ((i + current_batch) / num_images) * 100
                    self.root.after(0, lambda p=progress: self.progress_var.set(p))
                
                # Update UI with generated images
                self.root.after(0, lambda: self._display_generated_images(generated_images))
                
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Generation failed: {str(e)}"))
        finally:
            # Re-enable UI
            self.root.after(0, lambda: self.generate_btn.config(state='normal'))
            self.root.after(0, lambda: self.status_var.set("Generation complete!"))
            self.root.after(0, lambda: self.progress_var.set(100))
            
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def _display_generated_images(self, images):
        """Display generated images in the UI"""
        # Clear previous images
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        self.current_images = images
        
        # Calculate grid layout
        num_images = len(images)
        if num_images == 1:
            cols = 1
        elif num_images <= 4:
            cols = 2
        elif num_images <= 9:
            cols = 3
        elif num_images <= 16:
            cols = 4
        else:
            cols = 5
        
        # Display images in grid
        for i, img in enumerate(images):
            row = i // cols
            col = i % cols
            
            # Resize image for display
            display_size = 180
            img_resized = img.resize((display_size, display_size), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img_resized)
            
            # Create image frame
            img_frame = tk.Frame(self.scrollable_frame, bg='#3b3b3b', relief=tk.RAISED, bd=2)
            img_frame.grid(row=row, column=col, padx=5, pady=5, sticky='nsew')
            
            # Image label
            img_label = tk.Label(img_frame, image=photo, bg='#3b3b3b')
            img_label.image = photo  # Keep a reference
            img_label.pack(padx=5, pady=5)
            
            # Save button for individual image
            save_btn = tk.Button(img_frame, text=f"Save #{i+1}", 
                               command=lambda idx=i: self.save_single_image(idx),
                               bg='#4CAF50', fg='white', font=('Arial', 8))
            save_btn.pack(pady=(0, 5))
        
        # Configure grid weights
        for i in range(cols):
            self.scrollable_frame.columnconfigure(i, weight=1)
    
    def save_single_image(self, index):
        """Save a single image"""
        if index < len(self.current_images):
            filename = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
                initialname=f"generated_image_{index+1}.png"
            )
            if filename:
                self.current_images[index].save(filename)
                messagebox.showinfo("Success", f"Image saved as {filename}")
    
    def save_all_images(self):
        """Save all generated images"""
        if not self.current_images:
            messagebox.showwarning("Warning", "No images to save!")
            return
        
        folder = filedialog.askdirectory(title="Select folder to save images")
        if folder:
            try:
                for i, img in enumerate(self.current_images):
                    filename = os.path.join(folder, f"generated_image_{i+1:03d}.png")
                    img.save(filename)
                messagebox.showinfo("Success", f"Saved {len(self.current_images)} images to {folder}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save images: {str(e)}")
    
    def clear_images(self):
        """Clear all displayed images"""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.current_images = []
        self.status_var.set("Images cleared")
    
    def create_interpolation(self):
        """Create interpolation between two random points"""
        if self.generator is None:
            messagebox.showerror("Error", "No model loaded!")
            return
        
        try:
            self.status_var.set("Creating interpolation...")
            
            with torch.no_grad():
                # Generate two random noise vectors
                noise1 = torch.randn(1, 256, 1, 1, device=self.device)
                noise2 = torch.randn(1, 256, 1, 1, device=self.device)
                
                # Create interpolation steps
                steps = 10
                interpolated_images = []
                
                for i in range(steps):
                    alpha = i / (steps - 1)
                    interpolated_noise = (1 - alpha) * noise1 + alpha * noise2
                    
                    fake_image = self.generator(interpolated_noise)
                    fake_image = fake_image * 0.5 + 0.5
                    fake_image = torch.clamp(fake_image, 0, 1)
                    
                    img_np = fake_image[0].permute(1, 2, 0).cpu().numpy()
                    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                    interpolated_images.append(img_pil)
                
                # Display interpolation
                self._display_generated_images(interpolated_images)
                self.status_var.set("Interpolation created!")
                
        except Exception as e:
            messagebox.showerror("Error", f"Interpolation failed: {str(e)}")

def run_enhanced_ui():
    """Run the enhanced image generator UI"""
    root = tk.Tk()
    app = EnhancedImageGeneratorUI(root)
    root.mainloop()

if __name__ == "__main__":
    run_enhanced_ui()
