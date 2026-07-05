# Stable Diffusion Studio

A Streamlit web app for generating images from text prompts using a pretrained 
Stable Diffusion pipeline from Hugging Face. Built to explore prompt engineering, 
inference optimization, and deploying generative AI models as usable tools.

## What it does
- Takes a natural language prompt and generates an image using Stable Diffusion
- Lets users adjust generation parameters (steps, guidance scale, seed) via a simple UI
- [Add any other real feature: image gallery, download button, style presets, etc.]

## How it works
- **Model**: Pretrained Stable Diffusion pipeline (`diffusers` library, Hugging Face)
- **Frontend**: Streamlit for the interactive UI
- **Pipeline**: User prompt → tokenization → diffusion sampling (DDIM/DDPM scheduler) 
  → decoded image output
- [Mention if you did anything custom: caching the model for faster reload, 
  batching, prompt templates, error handling for bad inputs, etc.]

## Tech Stack
Python · Hugging Face `diffusers` · PyTorch · Streamlit

## Screenshots
[Add 2-3 screenshots of the app running — this matters more than text]

## What I learned
- How diffusion models generate images from noise (forward/reverse process, 
  schedulers like DDPM vs DDIM)
- Working with pretrained generative models via Hugging Face's `diffusers` API
- Building a usable interface around a heavy ML model (loading time, GPU/CPU 
  handling, session state in Streamlit)

## Run it locally
\`\`\`bash
git clone https://github.com/Parthiv0121/stable-diffusion-studio
cd stable-diffusion-studio
pip install -r requirements.txt
streamlit run app.py
\`\`\`

## Future improvements
- [Anything real you'd want to add: fine-tuning on custom dataset, negative 
  prompts, upscaling, etc.]
