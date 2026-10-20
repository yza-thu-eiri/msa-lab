"""准备 batch/初始化对照，验证数据子集及 Main 不变，记录离线参照。"""
import copy
import json
import math
from pathlib import Path
import torch
from audit_router_checkpoint_function import ROOT, RUN, file_sha256, tensor_sha256
from msa_lab.config import ExperimentConfig
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.data.tiny_shakespeare import CharTokenizer, load_tiny_shakespeare_text, split_train_valid, sample_next_token_batch


def main():
    torch.set_num_threads(2)
    base = json.loads((RUN / 'config.json').read_text())
    cfg = ExperimentConfig.from_dict(base)
    source = ROOT / base['train']['initialize_from']
    payload = torch.load(source, map_location='cpu', weights_only=False)
    text = load_tiny_shakespeare_text(ROOT / cfg.train.corpus_path)
    ids, _ = split_train_valid(CharTokenizer.from_text(text).encode(text), train_fraction=cfg.train.train_fraction)
    def batch(size):
        return sample_next_token_batch(ids, batch_size=size, seq_len=128, generator=torch.Generator().manual_seed(cfg.train.seed+1))
    x,y=batch(32); x8,y8=batch(8)
    assert torch.equal(x[:8],x8) and torch.equal(y[:8],y8)
    expected=json.loads((RUN/'fixed_batch_function_audit.json').read_text())['batch']
    assert tensor_sha256(x)==expected['input_ids_sha256']
    assert tensor_sha256(y)==expected['labels_sha256']
    model=build_model_from_dense_anchor(cfg.model,seed=cfg.train.seed).cuda().eval()
    def evaluate(state, inputs, labels):
        model.load_state_dict(state)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(inputs.cuda(),labels.cuda(),main_mode='full',compute_routing_kl=True)
        return float(out.aux['layer_1.routing_kl'])
    subset_reference={'source_8':evaluate(payload['model'],x8,y8)}
    final=torch.load(RUN/'checkpoint_final.pt',map_location='cpu',weights_only=False)
    subset_reference['old_formal_final_8']=evaluate(final['model'],x8,y8)
    for name,size,seed in [('fixed_batch8_index_lr_1x',8,None),('fixed_batch32_random_index_seed_3101',32,3101),('fixed_batch32_random_index_seed_3102',32,3102)]:
        folder=RUN.parent/name
        folder.mkdir(exist_ok=False)
        config=copy.deepcopy(base)
        config['train'].update(batch_size=size,run_dir=str(folder),resume_from=None,steps=None)
        state=copy.deepcopy(payload['model'])
        if seed is not None:
            generator=torch.Generator().manual_seed(seed)
            for key in ['blocks.1.attn.q_idx_proj.weight','blocks.1.attn.k_idx_proj.weight']:
                torch.nn.init.kaiming_uniform_(state[key],a=math.sqrt(5),generator=generator)
            changed=[k for k in state if not torch.equal(state[k],payload['model'][k])]
            assert set(changed)=={'blocks.1.attn.q_idx_proj.weight','blocks.1.attn.k_idx_proj.weight'}
            init={'schema_version':2,'model':state,'config':base,'trainer_state':{'global_step':0}}
            torch.save(init,folder/'initial_model.pt')
            config['train']['initialize_from']=str(folder/'initial_model.pt')
        ExperimentConfig.from_dict(config).validate()
        (folder/'launch_config.json').write_text(json.dumps(config,indent=2)+'\n')
        bx,by=batch(size)
        evidence={'source':str(source),'source_sha256':file_sha256(source),'index_init_seed':seed,
            'data_seed':cfg.train.seed+1,'batch_shape':list(bx.shape),
            'input_sha256':tensor_sha256(bx),'labels_sha256':tensor_sha256(by),
            'initial_kl':evaluate(state,bx,by),'subset_reference':subset_reference,
            'main_equal_to_source':True,'optimizer':'fresh AdamW','status':'prepared',
            'initialization':'B2 trained Index' if seed is None else 'Kaiming uniform, same repository initialization distribution'}
        (folder/'preflight.json').write_text(json.dumps(evidence,indent=2)+'\n')
        print(name,json.dumps(evidence),flush=True)


if __name__=='__main__':
    main()
