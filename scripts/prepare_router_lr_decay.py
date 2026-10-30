"""生成可溯源的 LR 干预副本，保留权重、Adam moments 和 step。"""
import copy
import json
from pathlib import Path

import torch

from audit_router_checkpoint_function import RUN, file_sha256
from msa_lab.config import ExperimentConfig


def main():
    source = RUN / "checkpoint_final.pt"
    target = RUN.parent / "fixed_batch_index_lr_0p1x_decay"
    target.mkdir(exist_ok=False)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    original = copy.deepcopy(payload["optimizer"]["state"])
    cfg = copy.deepcopy(payload["config"])
    cfg["train"].update(index_lr_multiplier=0.1, initialize_from=None,
                         resume_from=str(target / "checkpoint_lr_intervention.pt"),
                         run_dir=str(target), steps=None)
    lr = cfg["train"]["learning_rate"] * 0.1
    for group in payload["optimizer"]["param_groups"]:
        assert group["name"] == "index"
        group.update(lr=lr, initial_lr=lr)
    payload["scheduler"]["base_lrs"] = [lr]
    payload["scheduler"]["_last_lr"] = [lr]
    payload["config"] = cfg
    for key, values in original.items():
        for name, value in values.items():
            assert torch.equal(value, payload["optimizer"]["state"][key][name])
    ExperimentConfig.from_dict(cfg).validate()
    torch.save(payload, target / "checkpoint_lr_intervention.pt")
    (target / "decay_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    provenance = {"source": str(source), "source_sha256": file_sha256(source),
                  "step": payload["trainer_state"]["global_step"], "new_lr": lr,
                  "preserved": ["model", "Adam moments", "optimizer step", "trainer step", "RNG"],
                  "fixed_batch": "由原 seed+1 重建第一批，训练时不重新抽样",
                  "distance_origin": "本次续训起点"}
    (target / "intervention.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(provenance, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
