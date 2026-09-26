"""Expose first Conformer block boundaries to locate backend numerical drift."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import load_source
from tiled import EncoderTile
from export_tiled import compress
from export_utils import export

class Boundaries(EncoderTile):
    def forward(self, hidden, mask, valid, importance):
        projected=self.input(hidden)
        ff1=projected+self.layer.ff1(projected)*.5
        attn=ff1+self.layer.attn(ff1,mask)
        c=self.layer.conv
        norm=c.norm(attn)
        up=c.up(norm)
        a,b=up.chunk(2,dim=1)
        gated=a*b.sigmoid()*valid
        depth=c.depth(gated)
        scaled=depth*c.bn_scale+c.bn_bias
        activated=F.silu(scaled)
        down=c.down(activated)
        conv=attn+down
        ff2=conv+self.layer.ff2(conv)*.5
        outputs=(self.layer.norm(ff2)*valid,projected,ff1,attn,conv,ff2)
        return outputs+(norm,up,gated,depth,scaled,activated,down) if self.detailed else outputs

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--precision',choices=['fp16','w8a16'],default='w8a16')
    p.add_argument('--preserve-depthwise',action='store_true')
    p.add_argument('--fold-batchnorm',action='store_true')
    p.add_argument('--detailed',action='store_true')
    p.add_argument('--preserve-conv',nargs='*',default=[],choices=['up','depth','down'])
    args=p.parse_args();torch.set_num_threads(2);args.output.mkdir(parents=True,exist_ok=True)
    source,_=load_source(args.checkpoint,'encoder');width=1200
    inputs=dict(hidden=torch.zeros(1,160,1,width,dtype=torch.float16),mask=torch.zeros(width//200,200,1,200,dtype=torch.float16),valid=torch.ones(1,1,1,width,dtype=torch.float16),importance=torch.ones(1,1,1,width,dtype=torch.float16))
    model=Boundaries(source,0);model.detailed=args.detailed
    if args.fold_batchnorm:model.layer.conv.fold_batchnorm()
    model=compress(model,inputs,args.precision,preserve_depthwise=args.preserve_depthwise,preserve_conv=args.preserve_conv)
    names=['output','projected','ff1','attn','conv','ff2']
    if args.detailed:names+=['conv_norm','conv_up','conv_gated','conv_depth','conv_scaled','conv_activated','conv_down']
    export(model,inputs,args.output/'encoder_0.aimodel',outputs=names)
if __name__=='__main__':main()
