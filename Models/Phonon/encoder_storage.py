"""Copy the publisher's five-value encoder records without re-encoding them."""
import hashlib
import json


def write_encoder_records(checkpoint,output):
    records={}
    with (checkpoint/'model.fermion').open('rb') as source, (output/'encoder.fv').open('wb') as target:
        header=json.loads(source.read(int.from_bytes(source.read(8),'little')))
        for record in header['index']:
            data=source.read(record['b'])
            assert len(data)==record['b']
            if record['k']!='five_value': continue
            assert record['n'].startswith('encoder.layers.')
            records[record['n']]=dict(offset=target.tell(),bytes=len(data),shape=record['shape'])
            target.write(data)
    assert len(records)==264
    return records


def weight_spec(name,first,tensor,index):
    parts=name.split('.');assert parts[0]=='blocks' and parts[-1]=='weight'
    layer=first+int(parts[1]);tail='.'.join(parts[2:-1])
    mapping={'ff1.up':'feed_forward1.linear1','ff1.down':'feed_forward1.linear2',
        'ff2.up':'feed_forward2.linear1','ff2.down':'feed_forward2.linear2',
        'attention.q':'self_attn.q_proj','attention.k':'self_attn.k_proj',
        'attention.v':'self_attn.v_proj','attention.out':'self_attn.o_proj',
        'conv.up':'conv.pointwise_conv1','conv.down':'conv.pointwise_conv2'}
    if tail.startswith('attention.relative.'):
        assert parts[-2]=='project'
        head=int(parts[4]);assert 0<=head<8
        source='self_attn.relative_k_proj';layout='sinusoidal-relative';first_row=head*128
    else:
        source=mapping[tail];layout='row-major';first_row=0
    return dict(input=f'weight_{index}',tensor=f'encoder.layers.{layer}.{source}',layout=layout,
        first_row=first_row,shape=list(tensor.shape),
        sha256=hashlib.sha256(tensor.detach().half().numpy().tobytes()).hexdigest())
