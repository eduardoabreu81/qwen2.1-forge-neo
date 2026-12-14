"""reForge CPU check of the Qwen-Image 2.1 editing recipe (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import os
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
from modules_forge import family_hints, family_ui, families, native_pipeline  # noqa: E402

from lib_qwen21 import reference, reforge  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: no editing recipe for Qwen-Image 2.1", reforge.RECIPE not in (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()))
reforge.apply()
reforge.apply()  # twice (a UI reload) adds nothing twice
check("recipe registered once", (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()).count(reforge.RECIPE) == 1)

# the family as reForge builds it when the model loads
family = families.describe(comfy.supported_models.QwenImage21({"image_model": "qwen_image21"}))
check("family has the recipe", reforge.RECIPE in family.recipes, str(family.recipes))
check("recipe on by default", reforge.RECIPE in (family.defaults or {}).get("recipes", {}))
check("reForge shows its Reference images field for it", family_ui.takes_references(family))
p = types.SimpleNamespace(variant_recipes=None, variant_recipe=None, recipes=None)
active = native_pipeline.active(p, family, "encode")
check("the native path runs the recipe for the prompt", active and active[0][1] is reforge.text_encode_qwen_image21_edit, str(active))

# the real ComfyUI tokenizer of Qwen-Image 2.1, two pictures
from comfy.text_encoders.qwen_image21 import QwenImage21Tokenizer  # noqa: E402

tok = QwenImage21Tokenizer()
pics = [torch.rand(1, 512, 512, 3), torch.rand(1, 600, 900, 3)]
fitted = [reforge.fit(x) for x in pics]
out = tok.tokenize_with_weights("make the sky red", images=[reforge.on_white(x) for x in fitted])
flat = [t for batch in out["qwen3vl_8b"] for t in batch]
images_in = sum(1 for t, *_ in flat if isinstance(t, dict) and t.get("type") == "image")
check("one vision block per picture", images_in == 2, f"{images_in} image tokens")
check("vision tokens dropped for the latents (keep_vision off)", out.get("keep_vision") is False)

# sizes: aspect at 1024², multiples of 32, cropped not stretched (diffusers)
check("square picture -> 1024x1024", tuple(fitted[0].shape[1:3]) == (1024, 1024), str(tuple(fitted[0].shape[1:3])))
w, h = reference.size(900, 600)
check("3:2 picture -> multiples of 32 near 1024²", tuple(fitted[1].shape[1:3]) == (h, w) and h % 32 == 0 and w % 32 == 0, f"{tuple(fitted[1].shape[1:3])}")
rgba = torch.cat([torch.ones(1, 4, 4, 3) * 0.2, torch.zeros(1, 4, 4, 1)], dim=-1)
check("VAE gets RGBA (opaque added to RGB)", reforge.with_alpha(torch.rand(1, 4, 4, 3)).shape[-1] == 4 and float(reforge.with_alpha(torch.rand(1, 4, 4, 3))[..., 3].min()) == 1.0)
check("vision encoder gets the alpha composited over white", torch.allclose(reforge.on_white(rgba), torch.ones(1, 4, 4, 3)))


# the recipe end to end with a fake text encoder and VAE
class FakeClip:
    def tokenize(self, text, **kw):
        self.kw = kw
        return {"text": text}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {"image_slots": [0, 0]}]]


class FakeVae:
    def __init__(self):
        self.shapes = []

    def encode(self, x):
        self.shapes.append(tuple(x.shape))
        return torch.zeros(1, 64, 1, x.shape[1] // 16, x.shape[2] // 16)


clip, vae = FakeClip(), FakeVae()
cond = reforge.text_encode_qwen_image21_edit(clip, "make the sky red", vae=vae, image1=pics[0], image2=pics[1])
check("recipe: two pictures to the text encoder", len(clip.kw["images"]) == 2 and clip.kw["keep_vision"] is False)
check("recipe: RGBA to the VAE", all(s[-1] == 4 for s in vae.shapes), str(vae.shapes))
check("recipe: reference latents on the conditioning", len(cond[0][1].get("reference_latents", [])) == 2)
cond = reforge.text_encode_qwen_image21_edit(clip, "make the sky red", vae=None, image1=pics[0])
check("recipe without a VAE keeps the vision tokens", clip.kw["keep_vision"] is True and "reference_latents" not in cond[0][1])

# noise decorrelation: reForge makes every noise in comfy.sample.prepare_noise, which the extension wraps
import comfy.sample

original = comfy.sample.prepare_noise._qwen21_original
latent = torch.zeros(1, 64, 8, 8)
check("prepare_noise wrapped once", getattr(original, "_qwen21_original", None) is None)
reforge.decorrelate_with(None)
check("without references the noise is reForge's own", torch.equal(comfy.sample.prepare_noise(latent, 7), original(latent, 7)))
reforge.decorrelate_with([pics[0]])
shuffled = comfy.sample.prepare_noise(latent, 7)
base = original(latent, 7)
check("with a reference the noise is shuffled", not torch.equal(shuffled, base))
check("the same values, still Gaussian", torch.equal(shuffled.flatten().sort().values, base.flatten().sort().values))
check("reproducible for the same reference", torch.equal(shuffled, comfy.sample.prepare_noise(latent, 7)))
reforge.decorrelate_with([pics[1]])
check("another reference, another order", not torch.equal(shuffled, comfy.sample.prepare_noise(latent, 7)))
check("batched noise (noise_inds) works too", comfy.sample.prepare_noise(torch.zeros(2, 64, 8, 8), 7, noise_inds=[0, 1]).shape == (2, 64, 8, 8))
reforge.decorrelate_with(None)
check("after the generation the noise is reForge's own again", torch.equal(comfy.sample.prepare_noise(latent, 7), original(latent, 7)))

# transparency: reForge saves the VAE's alpha in every Qwen-Image 2.1 picture
import types

import numpy as np
from PIL import Image

from lib_qwen21 import alpha

rgba = np.full((64, 64, 4), 255, np.uint8)
rgba[..., :3] = 120
rgba[3, 3, 3] = 195  # the stray dip of an opaque picture
opaque = Image.fromarray(rgba, "RGBA")
plain = types.SimpleNamespace(extra_generation_params={}, prompt="a red bicycle")
check("not asked for: saved as RGB", alpha.keep_requested(plain, opaque).mode == "RGB")
cut = rgba.copy()
cut[:, :32, 3] = 0
asked = types.SimpleNamespace(extra_generation_params={"Transparent background": True}, prompt="a red bicycle")
kept = alpha.keep_requested(asked, Image.fromarray(cut, "RGBA"))
check("asked for: keeps its alpha", kept.mode == "RGBA" and np.asarray(kept)[:, :32, 3].max() == 0 and np.asarray(kept)[:, 40:, 3].min() == 255)
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
