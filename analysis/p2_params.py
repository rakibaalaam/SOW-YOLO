"""Why the P2 variant has fewer parameters than YOLO26-s: per-part parameter counts (no weights needed)."""
import copy, torch
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
NC, SC = 3, "s"
def probe(model, s=256):
    out, y = [], []
    x = torch.zeros(1, 3, s, s); model.eval()
    with torch.no_grad():
        for m in model.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x); y.append(x); out.append((s // x.shape[-1], x.shape[1]))
    return out
d = copy.deepcopy(yaml_model_load("yolo26s.yaml")); d.update(nc=NC, scale=SC); d.pop("yaml_file", None)
host = DetectionModel(copy.deepcopy(d), ch=3, nc=NC, verbose=False)
nb, head = len(d["backbone"]), d["head"]; p3, p4, p5 = head[-1][0]
pr = probe(host); p2 = max(i for i in range(nb) if pr[i][0] == 4); k = p3 - nb; c3 = head[k][3][0]
def block(c):
    r = copy.deepcopy(head[k]); return [-1, r[1], r[2], [c, *r[3][1:]]] if r[2] in ("C3k2", "C2f") else [-1, 2, "C3k2", [c, False]]
ins = [[-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, p2], 1, "Concat", [1]], block(c3 // 2),
       [-1, 1, "Conv", [c3 // 2, 3, 2]], [[-1, p3], 1, "Concat", [1]], block(c3)]
sh = len(ins); fix = lambda f: f + sh if (isinstance(f, int) and f > p3) else f
tail = []
for row in head[k + 1:-1]:
    r = copy.deepcopy(row); r[0] = [fix(x) for x in r[0]] if isinstance(r[0], list) else fix(r[0]); tail.append(r)
d2 = copy.deepcopy(d); d2["head"] = head[:k + 1] + ins + tail + [[[p3 + 3, p3 + 6, p4 + sh, p5 + sh], 1, "Detect", ["nc"]]]
p2m = DetectionModel(copy.deepcopy(d2), ch=3, nc=NC, verbose=False)
cnt = lambda ms: sum(p.numel() for m in ms for p in m.parameters())
for name, m in [("host", host), ("p2", p2m)]:
    det = m.model[-1]
    print(f"{name}: total {cnt(m.model)/1e6:.3f} M | backbone+neck {cnt(m.model[:-1])/1e6:.3f} M | Detect {cnt([det])/1e6:.3f} M | "
          f"Detect input ch {[c for c in getattr(det,'ch',[])] or 'n/a'} | box-branch width c2={det.cv2[0][0].conv.out_channels} cls-branch width c3={det.cv3[0][0][0].conv.out_channels if hasattr(det.cv3[0][0],'__getitem__') else det.cv3[0][0].conv.out_channels}")
