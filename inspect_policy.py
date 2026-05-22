import torch
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "model_800.pt"

print("Loading:", path)

# 1. 先尝试 TorchScript
try:
    model = torch.jit.load(path, map_location="cpu")
    print("This looks like a TorchScript model.")
    print(model)

    # 尝试打印 forward graph
    try:
        print(model.graph)
    except Exception as e:
        print("Could not print graph:", e)

    exit(0)

except Exception as e:
    print("Not TorchScript or failed torch.jit.load.")
    print("jit error:", e)

# 2. 再尝试普通 checkpoint
try:
    ckpt = torch.load(path, map_location="cpu")
    print("Loaded with torch.load.")
    print("Type:", type(ckpt))

    if isinstance(ckpt, dict):
        print("Checkpoint keys:")
        for k in ckpt.keys():
            print("  ", k)

        for k, v in ckpt.items():
            if hasattr(v, "shape"):
                print(k, v.shape)
            elif isinstance(v, dict):
                print(k, "is dict with", len(v), "items")

    else:
        print("Object:", ckpt)

except Exception as e:
    print("torch.load also failed.")
    print("error:", e)

