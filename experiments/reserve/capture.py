# SPDX-License-Identifier: Apache-2.0
"""Save one layer's NVFP4 MLP weights and real input activations for operator timing, and score a chat reply."""
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fakequant import load

torch.set_grad_enabled(False)
torch.set_num_threads(12)
path, text, layer, out = sys.argv[1], open(sys.argv[2]).read(), int(sys.argv[3]), sys.argv[4]
model, tok, proj = load(path, keep=False)
reply = ("The capital of France is Paris. It sits on the river Seine in the north of the country, and it is "
         "known for landmarks such as the Eiffel Tower, the Louvre and Notre-Dame Cathedral.")
chat = [{"role": "user", "content": "What is the capital of France? Answer in two sentences."}]
head = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
a = tok(head, add_special_tokens=False).input_ids
b = tok(reply, add_special_tokens=False).input_ids
logits = model(input_ids=torch.tensor([a + b])).logits[0].float()
nll = F.cross_entropy(logits[len(a) - 1:-1], torch.tensor(b), reduction="none")
print("chat reply NLL per token", round(nll.mean().item(), 4), "first tokens:",
      repr(tok.decode(logits[len(a) - 1:-1].argmax(-1)[:20])))
ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids[:, :2048]
save, hooks = {}, []
for leaf in ("gate_proj", "down_proj"):
    p = proj[f"layers.{layer}.mlp.{leaf}"]
    save |= {f"{leaf}.values": p.packed, f"{leaf}.scales": p.scale.view(torch.uint8).contiguous(),
             f"{leaf}.weight_mult": torch.tensor([p.weight_mult]), f"{leaf}.g": torch.tensor([p.g])}
    hooks.append(p.register_forward_pre_hook(lambda m, x, leaf=leaf: save.__setitem__(f"{leaf}.x", x[0][0].clone())))
model.model(input_ids=ids, use_cache=False)
save_file({k: v.contiguous() for k, v in save.items()}, out)
print({k: tuple(v.shape) for k, v in save.items()})
