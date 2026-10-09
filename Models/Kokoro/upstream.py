"""Load Apache-licensed Kokoro model/planning code without importing GPL backends."""
import ast
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
import sys
import types


def package_directory():
    spec = importlib.util.find_spec("kokoro")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the original Kokoro authoring package")
    return Path(spec.origin).parent


def model_class():
    # Original neural modules use both relative and absolute kokoro imports.
    # Supply the real package name without executing its pipeline-importing init.
    name = "kokoro"
    if name not in sys.modules:
        directory = package_directory()
        package = types.ModuleType(name)
        package.__path__ = [str(directory)]
        package.__package__ = name
        package.__spec__ = importlib.util.spec_from_file_location(name, directory / "__init__.py",
            submodule_search_locations=package.__path__)
        package.__version__ = importlib.metadata.version(name)
        sys.modules[name] = package
    return importlib.import_module(name + ".model").KModel


def quiet_pipeline(g2p, language="a"):
    # Importing kokoro.pipeline imports its GPL-backed phonemizer. Extract only
    # the original Apache-licensed planning methods, without executing imports.
    tree = ast.parse((package_directory() / "pipeline.py").read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KPipeline")
    names = {"tokens_to_ps", "waterfall_last", "tokens_to_text", "en_tokenize", "__call__"}
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for method in methods:
        method.returns = None
        for argument in [*method.args.args, *method.args.kwonlyargs]:
            argument.annotation = None
    from loguru import logger
    import re
    namespace = dict(logger=logger, re=re)
    module = ast.Module(body=[ast.ClassDef(name="KPipeline", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "kokoro-original-planner", "exec"), namespace)
    cls = namespace["KPipeline"]

    @dataclass
    class Result:
        graphemes: str
        phonemes: str
        tokens: object = None
        output: object = None
        text_index: object = None

    cls.Result = Result
    pipeline = cls()
    pipeline.lang_code = language
    pipeline.model = None
    pipeline.g2p = g2p
    return pipeline


def english_g2p(frontend):
    import json
    import numpy as np
    import torch
    from transformers import BartConfig, BartForConditionalGeneration
    from misaki import en
    frontend = Path(frontend)
    config = json.loads((frontend / "metadata.json").read_text())["bart"]
    layout = json.loads((frontend / "tensors.json").read_text())
    weights = np.memmap(frontend / "weights.f32", mode="r", dtype="<f4")
    model = BartForConditionalGeneration(BartConfig(**config)).cpu().eval()
    state = {name.removeprefix("bart."): torch.tensor(np.array(weights[entry["offset"]:entry["offset"] + int(np.prod(entry["shape"]))]).reshape(entry["shape"]))
        for name, entry in layout.items() if name.startswith("bart.")}
    model.load_state_dict(state)
    graphemes = {value:index for index,value in enumerate(config["grapheme_chars"])}
    phones = config["phoneme_chars"]

    class Fallback:
        def __call__(self, token):
            ids = [1]+[graphemes.get(char,3) for char in token.text]+[2]
            with torch.inference_mode():
                output = model.generate(torch.tensor([ids]))[0].tolist()
            return "".join(phones[index] for index in output if 3 < index < len(phones)),1

    return en.G2P(british=False, trf=False, fallback=Fallback(), unk="")
