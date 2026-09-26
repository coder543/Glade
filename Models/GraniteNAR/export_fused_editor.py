"""Export a fused editor probe with real weights; never changes attention context."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from ane import EditorLayer
from common import load_editor_layers
from export_tiled import compress
from export_utils import export
from tiled import EditorProject, EditorFinish, stabilize_editor


def export_shared(module, inputs, output, precision, eager=False):
    """Content-identical weights for fused and arbitrary-context entrypoints.

    Graph quantization replaces the Python module hierarchy, so export each
    entry from the same source layer. Verify the converter's payload sharing
    and device numerics before promoting a bundle.
    """
    if eager and precision == 'w8a16':
        from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig, ExecutionMode
        config = QuantizerConfig(global_config=None, execution_mode=ExecutionMode.EAGER)
        config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
        quantizer = Quantizer(module.float(), config)
        quantizer.prepare(tuple(value.float() for value in inputs.values())).half()
        module = quantizer.finalize().half()
    assert len(module.layers) == 1
    layer = module.layers[0]
    converter = TorchConverter()
    entries = [
        ('main', module, inputs, ['output']),
        ('project', EditorProject(layer), {k: v for k, v in inputs.items() if k != 'mask'}, ['query', 'key', 'value']),
        ('finish', EditorFinish(layer), dict(hidden=inputs['hidden'], attended=inputs['hidden'].clone()), ['output']),
    ]
    for name, model, arguments, outputs in entries:
        if not (eager and precision == 'w8a16'):
            model = compress(deepcopy(model), arguments, precision)
        ep = torch.export.export(model, tuple(arguments.values())).run_decompositions(get_decomp_table())
        converter.add_exported_program(ep, input_names=list(arguments), output_names=outputs, entrypoint_name=name)
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(output)
    print('Saved shared-entry asset', output, flush=True)

class FusedEditor(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.layers=nn.ModuleList([stabilize_editor(EditorLayer(x)) for x in sources])
    def forward(self, hidden, cos, sin, mask):
        for layer in self.layers: hidden=layer(hidden,cos,sin,mask)
        return hidden

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--positions',type=int,default=1024)
    p.add_argument('--layers',type=int,default=1)
    p.add_argument('--start-layer',type=int,default=0)
    p.add_argument('--with-tiled-entrypoints',action='store_true')
    p.add_argument('--eager-shared-quantization',action='store_true',help='Quantize one eager module shared by all three entrypoints')
    p.add_argument('--bundle-base',type=Path,help='Export all 40 layers and link unchanged assets from a validated tiled bundle')
    p.add_argument('--separate-fallback-assets',action='store_true',help='Benchmark prototype: separate fused graphs alongside the existing tiled fallback, duplicating editor weights')
    p.add_argument('--fused-only',action='store_true',help='Only fused editor graphs; recording runtime subdivides chunks exceeding this capacity')
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--precision',choices=['fp16','w8a16'],default='w8a16')
    args=p.parse_args();torch.set_num_threads(2)
    if args.positions < 32 or args.positions > 4096 or args.positions % 32:
        p.error('positions must be a multiple of 32 within 32...4096')
    if args.start_layer < 0 or args.layers < 1 or args.start_layer + args.layers > 40:
        p.error('layer range must be within the 40-layer editor')
    if args.separate_fallback_assets and not args.bundle_base:
        p.error('separate fallback assets require --bundle-base')
    if args.fused_only and (args.separate_fallback_assets or args.with_tiled_entrypoints):
        p.error('fused-only cannot include fallback entrypoints/assets')
    if args.bundle_base:
        metadata=json.loads((args.bundle_base/'metadata.json').read_text())
        if args.separate_fallback_assets and not metadata.get('split_editor_assets'):
            p.error('separate fallback experiment requires a base with split editor assets')
        if metadata.get('layout') != 'tiled-v1' or (not args.fused_only and (metadata['query_tile'] != args.positions or metadata['key_tile'] != args.positions)):
            p.error('bundle base must use matching full key/query tiles')
        if ('int8' if args.precision == 'w8a16' else 'fp16') != metadata['weight_precision']:
            p.error('bundle precision must match unchanged components')
        args.output.mkdir(parents=True,exist_ok=True)
        for source in args.bundle_base.iterdir():
            if source.name == 'metadata.json' or (args.fused_only and source.name == 'attention.aimodel') or (not args.separate_fallback_assets and source.name.startswith('editor_') and source.name != 'editor_head.aimodel'):
                continue
            destination=args.output/source.name
            if not destination.exists():destination.symlink_to(source.resolve(),target_is_directory=source.is_dir())
        for index in range(40):
            path=args.output/f'editor_{index}.aimodel'
            if args.reuse and path.exists():continue
            source,_=load_editor_layers(args.checkpoint,index,index+1)
            s=args.positions
            inputs=dict(hidden=torch.zeros(1,2048,1,s,dtype=torch.float16),cos=torch.ones(1,128,1,s,dtype=torch.float16),sin=torch.zeros(1,128,1,s,dtype=torch.float16),mask=torch.zeros(1,s,1,1,dtype=torch.float16))
            module=FusedEditor(source)
            if args.separate_fallback_assets or args.fused_only:
                export(compress(module,inputs,args.precision),inputs,path)
            else:
                export_shared(module,inputs,path,args.precision,args.eager_shared_quantization)
            del source,module,inputs
            gc.collect()
        metadata.update(fused_editor=True,split_editor_assets=args.separate_fallback_assets,fused_editor_only=args.fused_only)
        if args.fused_only:
            metadata.update(fused_editor_only=True, editor_positions=args.positions, query_tile=args.positions, key_tile=args.positions)
            metadata.pop('experimental_duplicate_editor_weights',None)
        if args.separate_fallback_assets:
            metadata['experimental_duplicate_editor_weights']=True
        else:
            metadata.pop('experimental_duplicate_editor_weights',None)
        (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return
    if args.with_tiled_entrypoints and args.layers != 1:
        p.error('shared tiled entrypoints require exactly one layer')
    source,_=load_editor_layers(args.checkpoint,args.start_layer,args.start_layer+args.layers)
    s=args.positions
    inputs=dict(hidden=torch.zeros(1,2048,1,s,dtype=torch.float16),cos=torch.ones(1,128,1,s,dtype=torch.float16),sin=torch.zeros(1,128,1,s,dtype=torch.float16),mask=torch.zeros(1,s,1,1,dtype=torch.float16))
    module=FusedEditor(source)
    if args.with_tiled_entrypoints:
        export_shared(module,inputs,args.output,args.precision,args.eager_shared_quantization)
    else:
        export(compress(module,inputs,args.precision),inputs,args.output)

if __name__=='__main__':main()
