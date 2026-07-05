import argparse
import os
from typing import Optional, Tuple

# Prevent OpenMP duplicate runtime crashes on some Windows environments.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from dotenv import load_dotenv
from diffusers import StableDiffusionPipeline

try:
    from langchain_core.prompts import PromptTemplate
    from langchain_groq import ChatGroq
except Exception:
    PromptTemplate = None
    ChatGroq = None

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
SD_MODEL = os.getenv("SD_MODEL", "runwayml/stable-diffusion-v1-5")

NEGATIVE_PROMPT = (
    "text, watermark, blur, distortion, low quality, low resolution, artifacts, "
    "bad anatomy, bad hands, bad face"
)

_IMAGE_PROMPT_TEMPLATE = """
You are a professional AI image prompt engineer.

Convert the user idea into a detailed, high-quality Stable Diffusion prompt.

User idea: {user_prompt}

Rules:
- Add realistic detail
- Add lighting, camera angle, style
- Make it cinematic and visually rich
- Do not explain anything

Return only the final image prompt.
"""

_PIPE = None
_DEVICE = None
_PROMPT_CHAIN = None


def _get_prompt_chain():
    """Create and cache the LLM prompt-enhancer chain when available."""
    global _PROMPT_CHAIN

    if _PROMPT_CHAIN is not None:
        return _PROMPT_CHAIN

    if not GROQ_API_KEY or PromptTemplate is None or ChatGroq is None:
        return None

    try:
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.7,
        )
        template = PromptTemplate(
            input_variables=["user_prompt"],
            template=_IMAGE_PROMPT_TEMPLATE,
        )
        _PROMPT_CHAIN = template | llm
        return _PROMPT_CHAIN
    except Exception:
        return None


def _get_pipeline() -> Tuple[StableDiffusionPipeline, str]:
    """Load and cache Stable Diffusion pipeline lazily."""
    global _PIPE, _DEVICE

    if _PIPE is not None and _DEVICE is not None:
        return _PIPE, _DEVICE

    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if _DEVICE == "cuda" else torch.float32

    _PIPE = StableDiffusionPipeline.from_pretrained(
        SD_MODEL,
        torch_dtype=dtype,
    )
    _PIPE = _PIPE.to(_DEVICE)

    if _DEVICE == "cpu":
        _PIPE.enable_attention_slicing()

    return _PIPE, _DEVICE


def _enhance_prompt(user_prompt: str) -> str:
    chain = _get_prompt_chain()
    if chain is None:
        return user_prompt.strip()

    try:
        response = chain.invoke({"user_prompt": user_prompt})
        content = response.content if hasattr(response, "content") else str(response)
        content = content.strip()
        return content if content else user_prompt.strip()
    except Exception:
        return user_prompt.strip()


def generate_image_from_text(
    user_prompt: str,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = None,
    use_prompt_enhancer: bool = True,
):
    if not user_prompt or not user_prompt.strip():
        raise ValueError("User prompt cannot be empty.")

    final_prompt = _enhance_prompt(user_prompt) if use_prompt_enhancer else user_prompt.strip()

    pipe, device = _get_pipeline()

    generator = None
    if seed is not None and int(seed) >= 0:
        generator = torch.Generator(device=device).manual_seed(int(seed))

    image = pipe(
        prompt=final_prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]

    return image, final_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate image from text prompt")
    parser.add_argument("--prompt", default="A futuristic cityscape at sunset", help="Text prompt")
    parser.add_argument("--output", default="generated_image.png", help="Output image filename")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Seed (-1/random if omitted)")
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Disable LLM prompt enhancement",
    )
    args = parser.parse_args()

    image, final_prompt = generate_image_from_text(
        user_prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        use_prompt_enhancer=not args.no_enhance,
    )

    image.save(args.output)
    print("Final Prompt:", final_prompt)
    print("Image saved as:", args.output)


if __name__ == "__main__":
    main()