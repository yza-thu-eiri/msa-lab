# Backward learning surface

Historical dense seed used ordinary PyTorch autograd. The P1 transparent fixed-support manual backward Oracle is already established in `src/msa_lab/reference/gathered_sparse_backward.py`. P3-C06 owns the hybrid bridge; new P5-C02/C03 own GPU sparse backward and complete training integration. See [canonical curriculum](../../../docs/learning/AI_INFRA_CURRICULUM.md) and CURRENT_STATE for the active TASK. No future interface or source change is authorized by this README.
