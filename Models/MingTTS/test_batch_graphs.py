"""Model-free spatial-lane independence checks; explicitly run in a Torch venv."""
import unittest
import torch
from graphs import QwenBlock, DiTBlock, qwen_inputs


class BatchGraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    @staticmethod
    def linear(state, prefix, output, input):
        state[prefix + '.weight'] = torch.randn(output, input) * .02
        state[prefix + '.bias'] = torch.randn(output) * .01

    def test_language_lanes_have_independent_attention_and_cache(self):
        state = {x + '.weight': torch.rand(896) + .5 for x in ['input_layernorm', 'post_attention_layernorm']}
        for name, width in [('q_proj',896),('k_proj',128),('v_proj',128),('o_proj',896)]:
            self.linear(state,'self_attn.'+name,width,896)
        for name, out, inp in [('gate_proj',16,896),('up_proj',16,896),('down_proj',896,16)]:
            self.linear(state,'mlp.'+name,out,inp)
        for attention in ['repeated-kv','per-head']:
            module=QwenBlock(state,'',attention=attention,normalization='bounded-fp16').eval()
            inputs=qwen_inputs(3,8,1,offset=4,past=4,lanes=4)
            for name in ['hidden','keys','values']:inputs[name]=torch.randn_like(inputs[name])
            # Give lanes different masks/positions too; no lane may borrow a peer's history.
            for lane in range(4):
                one=qwen_inputs(3,8,1,offset=lane+1,past=lane+1)
                for name in ['cos','sin','mask']:inputs[name][:,:,lane:lane+1]=one[name]
            with torch.inference_mode():
                batch=module(**inputs)
                singles=[module(**{n:v[:,:,i:i+1] for n,v in inputs.items()}) for i in range(4)]
            for output in range(3):
                expected=torch.cat([v[output] for v in singles],dim=2)
                torch.testing.assert_close(batch[output],expected,atol=3e-6,rtol=1e-5)

    def test_flow_attention_keeps_cfg_and_spatial_lanes_independent(self):
        state={name+'.weight':torch.rand(1024)+.5 for name in ['norm1','norm2']}
        for name in ['to_q','to_k','to_v']:self.linear(state,'attn.'+name,1024,1024)
        self.linear(state,'attn.to_out.0',1024,1024)
        self.linear(state,'mlp.ff.0.0',16,1024);self.linear(state,'mlp.ff.2',1024,16)
        for positions, separate, cfg in [(3,False,2),(2,True,1)]:
            module=DiTBlock(state,'',torch.arange(32).float()*.01,positions,
                            independent_attention_lanes=separate).eval()
            inputs=torch.randn(cfg,1024,4,positions)
            with torch.inference_mode():
                batch=module(inputs)
                expected=torch.cat([module(inputs[:,:,i:i+1]) for i in range(4)],2)
            torch.testing.assert_close(batch,expected,atol=4e-6,rtol=1e-5)


if __name__=='__main__':unittest.main()
