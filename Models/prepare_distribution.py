"""Materialize a scratch bundle as regular files for CLI/Lexeme import.

Weights stay outside Git. Destination must be new; source assets are untouched.
"""
import argparse
import json
from pathlib import Path
import shutil
import uuid

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--silero',type=Path)
    args=p.parse_args()
    if args.output.exists() or args.output.is_symlink():raise FileExistsError(args.output)
    metadata=json.loads((args.source/'metadata.json').read_text())
    if metadata.get('layout')!='tiled-v1':raise ValueError('This packaging helper expects tiled-v1')
    if metadata.get('experimental_duplicate_editor_weights'):
        raise ValueError('The separate fused/fallback experiment duplicates editor weights; use the validated distribution bundle instead')
    if metadata.get('fused_editor_only') and (not metadata.get('fused_editor') or metadata.get('split_editor_assets') or metadata['editor_positions'] > metadata['query_tile'] or metadata['query_tile'] != metadata['key_tile']):
        raise ValueError('Invalid fused-only configuration')
    names=[f'encoder_{i}' for i in range(16)]+['ctc_head','projector','editor_head']
    if not metadata.get('fused_editor_only'):names.append('attention')
    names += ([f'editor_{i}_{stage}' for i in range(40) for stage in ['project','finish']]
              if metadata.get('split_editor_assets') else [f'editor_{i}' for i in range(40)])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    stage=args.output.with_name(args.output.name+'.partial-'+uuid.uuid4().hex)
    stage.mkdir()
    try:
        for name in ['metadata.json','embeddings.f16','tokenizer.json']:
            shutil.copyfile(args.source/name,stage/name)
        for i,name in enumerate(names):
            shutil.copytree(args.source/(name+'.aimodel'),stage/(name+'.aimodel'),symlinks=False)
            if i%10==0:print('Copied',i+1,'of',len(names),'graphs',flush=True)
        if args.silero:
            vad=stage/'silero';vad.mkdir()
            for name in ['metadata.json','LICENSE']:shutil.copyfile(args.silero/name,vad/name)
            shutil.copytree(args.silero/'silero.aimodel',vad/'silero.aimodel',symlinks=False)
        for name in ['LICENSE','NOTICE']:
            if (args.source/name).is_file():shutil.copyfile(args.source/name,stage/name)
        paths=list(stage.rglob('*'))
        if any(p.is_symlink() for p in paths):raise ValueError('Unexpected symlink in materialized bundle')
        total=sum(p.stat().st_size for p in paths if p.is_file())
        (stage/'PROVENANCE.json').write_text(json.dumps(dict(repository=metadata['repository'],revision=metadata['revision'],source_bundle=args.source.name,source_bytes=total,notes='Regular-file copy of validated export; no weights are included in the Swift source repository.'),indent=2)+'\n')
        stage.rename(args.output)
        print('Materialized',args.output,'bytes',total,flush=True)
    finally:
        if stage.exists():shutil.rmtree(stage)
if __name__=='__main__':main()
