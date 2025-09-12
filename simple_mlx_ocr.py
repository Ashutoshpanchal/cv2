#!/usr/bin/env python3
"""
Simple MLX Vision OCR for License Plates
"""

import sys
from PIL import Image

def main():
    
        # Try to import MLX vision
        import mlx.core as mx
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        print("Loading MLX vision model...")
        # Use a proper vision model (not text-only)
        model_name = "mlx-community/llava-interleave-qwen-0.5b-4bit"
        model, processor = load(model_name)
        config = load_config(model_name)
        
        # Load image
        image = Image.open('./i.jpeg')
        print(f"Image loaded: {image.size}")
        
        # Simple prompt
        prompt = "What text is on this license plate?"
        formatted_prompt = apply_chat_template(
                processor, config, prompt, num_images=1
            )
        # Generate
        print("Reading license plate...")
        response = generate(model, processor, formatted_prompt, image)
        
        print(f"Result: {response}")
        


if __name__ == "__main__":
    main()



