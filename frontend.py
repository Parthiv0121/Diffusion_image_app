import inspect
import io
import os
import traceback
from typing import Callable, Optional, Tuple

import streamlit as st

# Prevent OpenMP duplicate runtime crashes seen on some Windows setups.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

st.set_page_config(
    page_title="AI Image Generator create by Parthiv Baruah",
    page_icon=":art:",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_backend_generator() -> Tuple[Optional[Callable], Optional[str]]:
    """Load backend.generate_image_from_text if available."""
    try:
        import importlib

        backend = importlib.import_module("backend")
        fn = getattr(backend, "generate_image_from_text", None)
        if fn is None:
            return None, "`generate_image_from_text` was not found in backend.py."
        return fn, None
    except Exception as exc:
        return None, f"Could not import backend.py: {exc}"


@st.cache_resource(show_spinner=False)
def get_fallback_pipeline():
    """Load a local Stable Diffusion pipeline if backend import fails."""
    import torch
    from diffusers import StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
    if device == "cpu":
        pipe.enable_attention_slicing()

    return pipe, device


def image_to_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def generate_with_fallback(prompt: str, steps: int, guidance: float, seed: int):
    import torch

    pipe, device = get_fallback_pipeline()

    generator = None
    if seed >= 0:
        generator = torch.Generator(device=device).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
    )
    return result.images[0]


def call_backend(backend_fn: Callable, prompt: str, steps: int, guidance: float, seed: int):
    """Call backend function with optional advanced params when supported."""
    kwargs = {}
    params = inspect.signature(backend_fn).parameters

    if "num_inference_steps" in params:
        kwargs["num_inference_steps"] = steps
    if "guidance_scale" in params:
        kwargs["guidance_scale"] = guidance
    if "seed" in params:
        kwargs["seed"] = None if seed < 0 else int(seed)

    return backend_fn(prompt, **kwargs)


def main() -> None:
    st.title("AI Image Generation App By Parthiv Baruah")
    st.caption("Enter a prompt and generate an image with Streamlit.")

    with st.sidebar:
        st.subheader("Generation Settings")
        steps = st.slider("Inference Steps", min_value=10, max_value=60, value=30, step=1)
        guidance = st.slider("Guidance Scale", min_value=1.0, max_value=15.0, value=7.5, step=0.5)
        seed = st.number_input(
            "Seed (-1 for random)",
            min_value=-1,
            max_value=2_147_483_647,
            value=-1,
            step=1,
        )

    prompt = st.text_area(
        "Describe the image",
        placeholder="Example: A futuristic cityscape at sunset, cinematic lighting, ultra detailed",
        height=130,
    )

    col1, _ = st.columns([1, 5])
    with col1:
        generate_btn = st.button("Generate", type="primary", use_container_width=True)

    if not generate_btn:
        return

    if not prompt.strip():
        st.error("Please enter a prompt before generating an image.")
        return

    enhanced_prompt = None

    with st.spinner("Generating image..."):
        backend_fn, backend_error = get_backend_generator()

        try:
            if backend_fn is not None:
                output = call_backend(
                    backend_fn=backend_fn,
                    prompt=prompt,
                    steps=steps,
                    guidance=guidance,
                    seed=int(seed),
                )
                if isinstance(output, tuple) and len(output) >= 2:
                    image, enhanced_prompt = output[0], output[1]
                else:
                    image = output
            else:
                st.warning("Backend load failed. Using fallback model path.")
                st.caption(backend_error)
                image = generate_with_fallback(
                    prompt=prompt,
                    steps=steps,
                    guidance=guidance,
                    seed=int(seed),
                )
        except Exception as exc:
            st.error(f"Image generation failed: {exc}")
            st.code(traceback.format_exc())
            return

    st.success("Image generated successfully.")

    st.image(image, caption="Generated Image", use_container_width=True)

    final_prompt = enhanced_prompt if enhanced_prompt else prompt
    with st.expander("Prompt used", expanded=bool(enhanced_prompt)):
        if enhanced_prompt:
            st.write("Enhanced prompt from backend:")
        else:
            st.write("Original prompt:")
        st.code(final_prompt)

    st.download_button(
        label="Download PNG",
        data=image_to_bytes(image),
        file_name="generated_image.png",
        mime="image/png",
        use_container_width=False,
    )


if __name__ == "__main__":
    main()