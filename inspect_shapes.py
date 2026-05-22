import torch

ckpt = torch.load("model_800.pt", map_location="cpu", weights_only=False)
sd = ckpt["model_state_dict"]

print("iter:", ckpt.get("iter"))

infos = ckpt.get("infos")
if isinstance(infos, dict):
    print("infos keys:", list(infos.keys()))
else:
    print("infos type:", type(infos))

print("\nmodel_state_dict:")
for k, v in sd.items():
    print(k, tuple(v.shape))
