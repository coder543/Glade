"""Public Core AI graph export shared by Granite NAR authoring tools."""
from coreai_torch import TorchConverter, get_decomp_table
import torch


def export(module, inputs, asset, outputs=("output",), dynamic_shapes=None, static_shapes=None):
    print("Exporting", asset, flush=True)
    ep = torch.export.export(module, tuple(inputs.values()), dynamic_shapes=dynamic_shapes).run_decompositions(get_decomp_table())
    program = TorchConverter().add_exported_program(ep, input_names=list(inputs), output_names=outputs).to_coreai()
    if static_shapes:
        program.set_static_shape_config("main", static_shapes)
    program.optimize()
    program.save_asset(asset)
    print("Saved", asset, flush=True)
