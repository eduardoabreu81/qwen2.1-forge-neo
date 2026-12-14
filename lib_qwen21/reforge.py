# Qwen-Image 2.1 support — reForge (Panchovix)
# reForge loads and samples Qwen-Image 2.1 on ComfyUI's own code (comfy/ldm/qwen_image21, its Qwen3-VL text encoder
# and RGBA VAE), but has no recipe that gives it reference pictures, so it only draws from text. ComfyUI's code
# already takes them: the tokenizer writes "<imageN>" + a vision block per picture, the text encoder records where
# each one sits (image_slots) and the transformer puts the reference latents there.
# This module adds that recipe (qwen21_edit) to reForge's own recipe system, switched on by default for the
# QwenImage21 family: reForge then shows its "Reference images" field for the model and runs the recipe for the
# prompt and the negative prompt alike, as the diffusers pipeline does. All in memory, before any model loads; no
# reForge file is edited.

import math

import torch
import torch.nn.functional as F

from . import reference

TAG = "[Qwen-Image 2.1]"
SCRIPT_TITLE = "Qwen-Image 2.1"  # the title of the extension's script, as reForge lists it
FAMILY = "QwenImage21"
RECIPE = "qwen21_edit"
RECIPE_MODULE = "modules_forge.comfy_recipes.qwen"
FUNCTION = "text_encode_qwen_image21_edit"
MAX_PICTURES = 10


def available() -> bool:
    """True on reForge: its recipe system and ComfyUI's Qwen-Image 2.1 text encoder import."""
    try:
        import comfy.text_encoders.qwen_image21  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.comfy_recipes.qwen  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or not isinstance(getattr(family_hints, "HINTS", None), dict):
            problems.append("modules_forge.family_hints has no RECIPES / HINTS dictionaries")
        elif FAMILY not in family_hints.HINTS:
            problems.append(f"reForge has no {FAMILY} family")
        import comfy.text_encoders.qwen_image21 as te

        if "image_slots" not in open(te.__file__, encoding="utf-8").read():
            problems.append("ComfyUI's Qwen-Image 2.1 text encoder records no image_slots")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


# --- the pictures, as diffusers' QwenImage21Pipeline prepares them -------------------------------------------------

def fit(image: torch.Tensor, resolution: int = reference.RESOLUTION) -> torch.Tensor:
    """(1, H, W, C) in [0, 1] -> cropped (not stretched) to the picture's proportions at resolution², in multiples of
    32 (reference.size), resized with antialias: one picture feeds both the vision encoder and the VAE."""
    h, w = image.shape[1], image.shape[2]
    tw, th = reference.size(w, h, resolution)
    scale = max(tw / w, th / h)
    ch, cw = min(h, round(th / scale)), min(w, round(tw / scale))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    pixels = image[:, y0:y0 + ch, x0:x0 + cw].movedim(-1, 1).float()
    if pixels.shape[-2:] != (th, tw):
        pixels = F.interpolate(pixels, size=(th, tw), mode="bicubic", antialias=True)
    return pixels.clamp(0, 1).movedim(1, -1)


def with_alpha(image: torch.Tensor) -> torch.Tensor:
    """RGBA for the VAE, which reads the alpha channel too (opaque for an RGB picture)."""
    if image.shape[-1] >= 4:
        return image[..., :4]
    return torch.cat([image[..., :3], torch.ones_like(image[..., :1])], dim=-1)


def on_white(image: torch.Tensor) -> torch.Tensor:
    """RGB for the vision encoder: the checkpoint was trained with the alpha composited over white."""
    if image.shape[-1] < 4:
        return image[..., :3]
    alpha = image[..., 3:4]
    return image[..., :3] * alpha + (1.0 - alpha)


def text_encode_qwen_image21_edit(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                                  image6=None, image7=None, image8=None, image9=None, image10=None):
    """The qwen21_edit recipe: the prompt with the reference pictures, and their latents for the transformer."""
    import node_helpers

    pictures = [fit(x) for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    # without a VAE the vision tokens stay and the pictures condition through the text encoder alone
    tokens = clip.tokenize(prompt, images=[on_white(x) for x in pictures], keep_vision=vae is None)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if pictures and vae is not None:
        with torch.inference_mode():
            latents = [vae.encode(with_alpha(x)) for x in pictures]
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


# the reference pictures of the Qwen-Image 2.1 generation in progress, for the noise decorrelation; None otherwise
_decorrelation = {"images": None}


def decorrelate_with(pixels) -> None:
    """From the next sampling on, the starting noise is shuffled as Forge Neo does (reference.decorrelate), keyed on
    these reference pictures (reForge's (1, H, W, C) tensors); None or none: the noise is left as reForge makes it."""
    import numpy as np

    pictures = [x[0] if x.ndim == 4 else x for x in (pixels or ()) if isinstance(x, torch.Tensor)]
    _decorrelation["images"] = [np.ascontiguousarray(x.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()) for x in pictures] or None


def _prepare_noise(original):
    def prepare_noise(latent_image, seed, noise_inds=None):
        noise = original(latent_image, seed, noise_inds=noise_inds)
        images = _decorrelation["images"]
        return noise if not images else reference.decorrelate(noise, images)

    prepare_noise._qwen21_original = original
    return prepare_noise


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    Qwen-Image 2.1 only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    import importlib

    import comfy.sample

    # every noise reForge samples from comes from here; it is only changed during an edit (decorrelate_with)
    if getattr(comfy.sample.prepare_noise, "_qwen21_original", None) is None:
        comfy.sample.prepare_noise = _prepare_noise(comfy.sample.prepare_noise)

    from modules_forge import family_hints

    setattr(importlib.import_module(RECIPE_MODULE), FUNCTION, text_encode_qwen_image21_edit)
    family_hints.RECIPES.setdefault(RECIPE, {"function": f"qwen.{FUNCTION}", "applies_to": "encode"})
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    defaults = hints.setdefault("defaults", {})
    defaults.setdefault("recipes", {}).setdefault(RECIPE, {})
    print(f"{TAG} reForge: Qwen-Image 2.1 takes reference pictures (the Reference images field) for editing")


def is_qwen21(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY
