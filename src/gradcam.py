"""RQ3 step 2: Grad-CAM of the handoff ResNet-50 on a fixed set of known test images.

    python src/gradcam.py
Selection (deterministic): every misclassified test image + N_CORRECT correctly classified images per class
(random with seed 0). Target = the predicted class (what the model "looked at" for its answer); target layer
= model.layer4[-1]. Writes:
    figures/rq3/gradcam/<class>/<file>.jpg    side-by-side: image | overlay
    figures/rq3/gradcam_sheet_<group>.png      contact sheets for the report (errors / correct)
    outputs/rq3/gradcam_index.csv             path,label,pred,correct,conf,overlay
    outputs/rq3/cams.npz                      raw 7x7-upsampled CAMs (224x224) keyed by path, for masking stats
    review/gradcam_coding.html                coding page: 1 = food, 2 = background, 3 = both (+ note)
"""
import csv
import html
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names, load_resnet  # noqa: E402
from common.config import data_root  # noqa: E402
from common.data import eval_transform  # noqa: E402

N_CORRECT = 4
SIZE = 224


def view(path):
    """The exact 224x224 crop the model sees (Resize 256 + CenterCrop 224), as float RGB in [0, 1]."""
    with Image.open(data_root() / path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = 256 / min(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        w, h = im.size
        l, t = (w - SIZE) // 2, (h - SIZE) // 2
        return np.asarray(im.crop((l, t, l + SIZE, t + SIZE)), dtype=np.float32) / 255


def select():
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/resnet50_full/preds.csv", encoding="utf-8"))
            if r["split"] == "test"]
    wrong = [r for r in rows if r["label"] != r["pred"]]
    rng = random.Random(0)
    right = []
    for i in range(len(class_names())):
        pool = sorted((r for r in rows if r["label"] == r["pred"] == str(i)), key=lambda r: r["path"])
        right += rng.sample(pool, N_CORRECT)
    return wrong, right


def sheet(items, title, out):
    names = class_names()
    cols = 6
    nrow = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(nrow, cols, figsize=(cols * 2.1, nrow * 2.35))
    for ax in axes.flat:
        ax.axis("off")
    for ax, it in zip(axes.flat, items):
        ax.imshow(it["overlay"])
        ax.set_title(f"{names[int(it['label'])]} → {names[int(it['pred'])]}", fontsize=7,
                     color="#c0392b" if it["label"] != it["pred"] else "#1d1d1b")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    names = class_names()
    dev = torch.device("cpu")  # MPS lacks some backward hooks; 81 images on CPU take ~1 min
    model = load_resnet(str(ROOT / "outputs/resnet50_full/model.pt")).to(dev)
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    tf = eval_transform()

    wrong, right = select()
    fig_dir = ROOT / "figures/rq3/gradcam"
    out_dir = ROOT / "outputs/rq3"
    out_dir.mkdir(parents=True, exist_ok=True)
    index, cams, items = [], {}, []
    for r in wrong + right:
        with Image.open(data_root() / r["path"]) as im:
            x = tf(im.convert("RGB"))[None].to(dev)
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(r["pred"]))])[0]
        img = view(r["path"])
        ov = show_cam_on_image(img, g, use_rgb=True)
        both = np.concatenate([(img * 255).astype(np.uint8), np.full((SIZE, 6, 3), 255, np.uint8), ov], axis=1)
        lab = names[int(r["label"])]
        dst = fig_dir / lab / Path(r["path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(both).save(dst, quality=90)
        cams[r["path"]] = g.astype(np.float16)
        it = {**r, "correct": int(r["label"] == r["pred"]), "overlay_file": str(dst.relative_to(ROOT)), "overlay": ov}
        items.append(it)
        index.append({k: it[k] for k in ("path", "label", "pred", "correct", "conf")} | {"overlay": it["overlay_file"]})

    with open(out_dir / "gradcam_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    np.savez_compressed(out_dir / "cams.npz", paths=np.array(list(cams)), cams=np.stack(list(cams.values())))
    sheet([i for i in items if not i["correct"]], f"Grad-CAM, all {len(wrong)} misclassified test images "
          "(true → predicted)", ROOT / "figures/rq3/gradcam_sheet_errors.png")
    sheet([i for i in items if i["correct"]], f"Grad-CAM, {N_CORRECT} correct test images per class",
          ROOT / "figures/rq3/gradcam_sheet_correct.png")
    coding_page(index)
    print(f"{len(wrong)} wrong + {len(right)} correct -> figures/rq3/gradcam/, outputs/rq3/, review/gradcam_coding.html")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Grad-CAM coding</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--quiet:#6b6b66;--line:#ddd;--acc:#2f5fd0}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--card:#262624;--ink:#eee;--quiet:#a3a39d;--line:#3a3a37}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,sans-serif}
header{display:flex;gap:12px;flex-wrap:wrap;align-items:center;padding:10px 16px;background:var(--card);border-bottom:1px solid var(--line)}
main{max-width:1000px;margin:0 auto;padding:16px}img{width:100%;border-radius:8px;background:#000}
.k{display:inline-block;border:1px solid var(--line);border-radius:4px;padding:0 6px;font:12px monospace}
.btns button{font:inherit;padding:8px 14px;margin-right:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.btns button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
input,button{font:inherit}#note{width:100%;padding:6px;margin-top:8px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px}
.meta{color:var(--quiet)}.wrong{color:#c0392b;font-weight:600}
</style></head><body>
<header><b>Grad-CAM coding</b><span id="pos"></span><span class="meta" id="done"></span><span style="flex:1"></span>
<span class="meta"><span class="k">1</span> food <span class="k">2</span> background <span class="k">3</span> both
<span class="k">←</span><span class="k">→</span> move</span><button id="exp">Export CSV</button></header>
<main><div id="title"></div><img id="img"><div class="btns" style="margin-top:12px">
<button data-v="food">1 Food</button><button data-v="background">2 Background</button><button data-v="both">3 Both</button></div>
<input id="note" placeholder="Note (optional): e.g. bowl, paper bag, text, hand, sauce">
<p class="meta">Left: the image the model sees. Right: Grad-CAM for the <b>predicted</b> class.
Code where the warm (red/yellow) region mainly lies: on the food, on the background (plate/bowl/bag/table/text/hand), or clearly on both.</p></main>
<script>
const ITEMS=__ITEMS__, KEY="gradcam-coding";let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function show(){const x=ITEMS[i],s=S[x.path]||{};$("img").src="../"+x.overlay;$("pos").textContent=`${i+1} / ${ITEMS.length}`;
$("title").innerHTML=`<b>${x.label_name}</b> → <span class="${x.correct=="1"?"":"wrong"}">${x.pred_name}</span> <span class="meta">conf ${x.conf} · ${x.path}</span>`;
document.querySelectorAll(".btns button").forEach(b=>b.classList.toggle("on",b.dataset.v===s.focus));$("note").value=s.note||"";
$("done").textContent=`${Object.values(S).filter(v=>v.focus).length} coded`}
function set(v){const x=ITEMS[i];S[x.path]={...(S[x.path]||{}),focus:v};save();if(i<ITEMS.length-1)i++;show()}
document.querySelectorAll(".btns button").forEach(b=>b.onclick=()=>set(b.dataset.v));
$("note").oninput=e=>{const x=ITEMS[i];S[x.path]={...(S[x.path]||{}),note:e.target.value};save()};
document.addEventListener("keydown",e=>{if(e.target.id==="note")return;const m={"1":"food","2":"background","3":"both"};
if(m[e.key])set(m[e.key]);else if(e.key==="ArrowRight"&&i<ITEMS.length-1){i++;show()}else if(e.key==="ArrowLeft"&&i>0){i--;show()}});
$("exp").onclick=()=>{const q=v=>`"${String(v??"").replace(/"/g,'""')}"`;const L=["path,label,pred,correct,focus,note"].concat(
ITEMS.map(x=>[x.path,x.label_name,x.pred_name,x.correct,(S[x.path]||{}).focus,(S[x.path]||{}).note].map(q).join(",")));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([L.join("\n")+"\n"],{type:"text/csv"}));a.download="gradcam_cc323.csv";a.click()};
show();
</script></body></html>"""


def coding_page(index):
    names = class_names()
    items = [{**r, "label_name": names[int(r["label"])], "pred_name": names[int(r["pred"])]} for r in index]
    out = ROOT / "review" / "gradcam_coding.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(PAGE.replace("__ITEMS__", html.unescape(json.dumps(items))), encoding="utf-8")


if __name__ == "__main__":
    main()
