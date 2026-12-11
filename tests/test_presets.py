# Qwen-Image 2.1 support for Forge Neo
# The qwen21 UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
# older per-architecture tables (PresetArch member + presets.register). CPU only, with stand-ins for the few Forge
# modules presets.py touches.

import enum
import importlib
import sys
import types
import unittest
from contextlib import contextmanager

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


@contextmanager
def installed(stubs):
    """The stubs in sys.modules for the duration, and the extension's modules re-imported against them."""
    saved = {name: sys.modules.get(name) for name in stubs}
    ours = {name: mod for name, mod in sys.modules.items() if name.startswith("lib_qwen21")}
    sys.modules.update(stubs)
    for name in ours:
        del sys.modules[name]
    try:
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        for name in [n for n in sys.modules if n.startswith("lib_qwen21")]:
            del sys.modules[name]
        sys.modules.update(ours)


def schedulers(*names):
    return module("modules.sd_schedulers", schedulers_map={n: object() for n in names})


def registry(builtin=("sd", "flux")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module, *scheduler_names):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.sd_schedulers": schedulers(*scheduler_names),
                 "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module, "Viggle Turbo")
        with installed(stubs):
            presets = importlib.import_module("lib_qwen21.presets")
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["qwen21"]
        self.assertEqual((preset["name"], preset["arch"]), ("Qwen-Image-2.1", "qwen21"))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"]), ("Euler", "Viggle Turbo", 8, 1.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))

    def test_falls_back_to_simple(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("lib_qwen21.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered["qwen21"]["t2i"]["scheduler"], "Simple")

    def test_leaves_forge_qwen_image_alone(self):
        presets_module, registered = registry(builtin=("sd", "qwen21"))
        stubs, added = self.stubs(presets_module, "Viggle Turbo")
        with installed(stubs):
            presets = importlib.import_module("lib_qwen21.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered, {})


class TestTables(unittest.TestCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "flux": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.sd_schedulers": schedulers("Viggle Turbo"),
                 "modules.shared": module("modules.shared", opts=opts)}
        with installed(stubs):
            presets = importlib.import_module("lib_qwen21.presets")
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("qwen21", PresetArch.__members__)
        self.assertEqual(tables["SCHEDULERS"][PresetArch["qwen21"]], "Viggle Turbo")
        self.assertEqual(sorted(added), ["forge_checkpoint_qwen21", "qwen21_t2i_step"])
        self.assertEqual(added["qwen21_t2i_step"].default, 8)


if __name__ == "__main__":
    unittest.main()
