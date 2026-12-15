import sys, torch, torch.nn as nn
from unet_slim import UNetSlim

def macs(model, n_ch, size):
    total = [0]
    def conv(m, i, o):
        total[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def tconv(m, i, o):
        total[0] += i[0].numel() * (m.out_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    hs = []
    for m in model.modules():
        if isinstance(m, nn.ConvTranspose2d): hs.append(m.register_forward_hook(tconv))
        elif isinstance(m, nn.Conv2d): hs.append(m.register_forward_hook(conv))
    with torch.no_grad():
        model(torch.zeros(1, n_ch, size, size))
    for h in hs: h.remove()
    return total[0]

for name, n in [("c1", 13), ("c2", 12), ("c4", 4)]:
    m = UNetSlim(n_classes=2, n_channels=n, base=int(sys.argv[1]) if len(sys.argv) > 1 else 16).eval()
    p = sum(x.numel() for x in m.parameters())
    g = macs(m, n, 512)
    print(f"{name}: channels={n} params={p:,} MACs(512x512)={g/1e9:.3f} G FLOPs(2xMACs)={2*g/1e9:.3f} G")

