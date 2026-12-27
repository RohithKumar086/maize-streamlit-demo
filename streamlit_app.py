"""Beyond Attention Maps - maize drought-stress demo (Streamlit).

BMSCE AIML Mini Project (24AM5PWMPW), Team 9: Rohith Kumar, Rutvik S Upadhya, Sai Adithya D.
Guide: Prof. Spoorti Admani.

Tab 1  Growth method (main result): the plant that grew less since day 1 is drought-stressed.
Tab 2  ViT + Grad-CAM (the shortcut): single-image ViT-B/16, run on the photo and with the background removed (Test A).

Run locally:  pip install -r requirements.txt  &&  streamlit run streamlit_app.py
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from segment import segment_ngb_maize

HERE = Path(__file__).parent
SAMPLES = HERE
HF_REPO = "Rohith086/maize-vit-demo"          # free Hugging Face model repo that holds the weights
WEIGHTS_NAME = "vit_single_full.pt"
SEG = {'hue_low_1': [0, 60, 45], 'hue_high_1': [28, 255, 255], 'hue_low_2': [165, 60, 45], 'hue_high_2': [179, 255, 255], 'veg_threshold': 0.25, 'eps': 1e-05, 'morph_open_kernel': 3, 'morph_close_kernel': 7, 'vent_mode': 'component_anchor', 'top_vent_band_frac': 0.21, 'vent_wide_open_frac': 0.07, 'vent_wide_dilate_px': 10, 'vent_band_reject_frac': 0.55, 'stem_anchor_x': [0.22, 0.78], 'stem_anchor_y': [0.55, 0.99], 'ceiling_bar_min_w_frac': 0.65, 'ceiling_bar_max_h_frac': 0.25, 'min_component_area_frac': 0.002, 'min_plant_pct': 1.0, 'max_plant_pct': 65.0, 'yel_roi': {'y_top_rel': 0.0, 'y_bottom_rel': 0.85, 'half_width_rel': 0.28, 'pad_frac': 0.04, 'fallback_box': [0.2, 0.18, 0.8, 0.95]}}                                  # configs/default.yaml -> segmentation (project settings)
EXAMPLES = {"Trial 1, day 10": (1, 10), "Trial 2, day 6": (2, 6), "Trial 3, day 5": (3, 5)}

st.set_page_config(page_title="Maize drought demo", page_icon="🌽", layout="wide")


# ----------------------------------------------------------------------------- shared helpers
def load_rgb(src):
    return np.asarray(Image.open(src).convert("RGB"))


def to224(img):
    img = np.asarray(img)[..., :3]
    return cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA) if img.shape[:2] != (224, 224) else img


def plant_mask(rgb):
    """Project segmentation: HSV + BNDVI/GNDVI, vent and neighbour suppression. NGB camera: red = NIR."""
    return segment_ngb_maize(np.ascontiguousarray(rgb[..., ::-1]), SEG)[0] > 0


def show_mask(rgb, m):
    out = rgb.copy(); out[~m] = (out[~m] * 0.25).astype(np.uint8)
    return out


def sample(t, d, plant, kind):
    tag = "drought" if plant == 2 else "watered"
    return SAMPLES / f"T{t}_D{d}_P{plant}_{tag}_{kind}.jpg"


# ----------------------------------------------------------------------------- ViT model
class Single(nn.Module):
    def __init__(self, arch):
        super().__init__()
        import timm
        self.enc = timm.create_model(arch, pretrained=False, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.enc.num_features, 2))

    def forward(self, x):
        return self.head(self.enc(x))


def fetch_weights():
    """Download vit_single_full.pt from the Hugging Face model repo.

    Works both when the repo holds the single .pt file and when the .pt was unzipped before upload
    (a .pt file is a zip archive; Windows may extract it into a vit_single_full/ folder)."""
    import os, tempfile, zipfile
    from huggingface_hub import hf_hub_download, snapshot_download
    try:
        return hf_hub_download(HF_REPO, WEIGHTS_NAME)
    except Exception:
        pass
    snap = snapshot_download(HF_REPO, allow_patterns=["vit_single_full/**"])
    root = os.path.join(snap, "vit_single_full")
    out_path = os.path.join(tempfile.gettempdir(), WEIGHTS_NAME)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as out:   # rebuild the original .pt archive
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                full = os.path.join(dp, fn)
                out.write(full, os.path.relpath(full, root).replace(os.sep, "/"))
    return out_path


@st.cache_resource(show_spinner="Loading the ViT model (first time only, about 1 minute)...")
def load_vit():
    local = HERE / WEIGHTS_NAME
    if local.exists():
        path = local
    else:
        path = fetch_weights()
    ck = torch.load(path, map_location="cpu")
    model = Single(ck["arch"])
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    model.eval()
    return model, ck.get("classes", ["well-watered", "drought-stressed"])


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def vit_predict_cam(model, classes, rgb):
    """Prediction + Grad-CAM on the last transformer block (token grid 14 x 14)."""
    x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
    store = {}

    def hook(m, a, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = model.enc.blocks[-1].norm1.register_forward_hook(hook)
    out = model(x); h.remove()
    p = out.softmax(1)[0]; k = int(p.argmax())
    model.zero_grad(); out[0, k].backward()
    npt = model.enc.num_prefix_tokens
    a, g = store["a"][:, npt:], store["g"][:, npt:]
    n = int(round(a.shape[1] ** 0.5))
    cam = F.relu((g.mean(1, keepdim=True) * a).sum(-1)).view(1, 1, n, n)
    cam = F.interpolate(cam, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return classes[k], float(p[k].detach()), cam, (0.55 * rgb + 0.45 * heat).astype(np.uint8)


# ----------------------------------------------------------------------------- page
st.title("Beyond Attention Maps: maize drought-stress demo")
st.caption("BMSCE AIML Mini Project (24AM5PWMPW) · Team 9: Rohith Kumar, Rutvik S Upadhya, Sai Adithya D · "
           "Guide: Prof. Spoorti Admani")
tab1, tab2 = st.tabs(["1. Growth method (main result)", "2. ViT + Grad-CAM (the shortcut)"])

with tab1:
    st.write("Two plants photographed on the **same day**. For each plant give its **day-1** photo and **today's** "
             "photo from the same camera position. The plant that grew less since day 1 is called drought-stressed "
             "(86% balanced accuracy on unseen trials).")
    mode = st.radio("Images", ["Use an example", "Upload my own"], horizontal=True, key="g_mode")
    if mode == "Use an example":
        ex = st.selectbox("Example (Plant A = drought plant 2, Plant B = well-watered plant 3)", list(EXAMPLES))
        t, d = EXAMPLES[ex]
        files = [sample(t, d, 2, "day1"), sample(t, d, 2, "today"), sample(t, d, 3, "day1"), sample(t, d, 3, "today")]
    else:
        c = st.columns(4)
        labels = ["Plant A - day 1", "Plant A - today", "Plant B - day 1", "Plant B - today"]
        files = [c[i].file_uploader(labels[i], type=["jpg", "jpeg", "png"], key=f"up{i}") for i in range(4)]
    if all(f is not None for f in files):
        imgs = [to224(load_rgb(f)) for f in files]
        cols = st.columns(4)
        for col, im, lab in zip(cols, imgs, ["Plant A - day 1", "Plant A - today", "Plant B - day 1", "Plant B - today"]):
            col.image(im, caption=lab, width="stretch")
        if st.button("Compare growth", type="primary"):
            res = []
            for d1, d2 in ((imgs[0], imgs[1]), (imgs[2], imgs[3])):
                m1, m2 = plant_mask(d1), plant_mask(d2)
                g = float(np.log(max(m2.mean(), 1e-3) / max(m1.mean(), 1e-3)))
                res.append((g, m1.mean(), m2.mean(), np.hstack([show_mask(d1, m1), show_mask(d2, m2)])))
            (ga, a1, a2, va), (gb, b1, b2, vb) = res
            drought = "Plant A" if ga < gb else "Plant B"
            other = "Plant B" if drought == "Plant A" else "Plant A"
            m = st.columns(2)
            m[0].metric("Plant A growth since day 1", f"{ga:+.3f}", f"area {a1*100:.1f}% → {a2*100:.1f}%", delta_color="off")
            m[1].metric("Plant B growth since day 1", f"{gb:+.3f}", f"area {b1*100:.1f}% → {b2*100:.1f}%", delta_color="off")
            st.success(f"**{drought} is DROUGHT-STRESSED** (it grew less since day 1); {other} is well-watered. "
                       "This uses only the plant itself, not the background.")
            s = st.columns(2)
            s[0].image(va, caption="Plant A: segmented plant (day 1 | today)", width="stretch")
            s[1].image(vb, caption="Plant B: segmented plant (day 1 | today)", width="stretch")
    else:
        st.info("Upload all four photos to compare.")

with tab2:
    st.write("The single-image **ViT-B/16** scores **98%** balanced accuracy on unseen trials, but only **52%** once "
             "the background is removed (Test A), and only **2.7%** of its Grad-CAM heat falls on the plant. "
             "Try a photo and see where it looks.")
    mode2 = st.radio("Image", ["Use an example", "Upload my own"], horizontal=True, key="v_mode")
    if mode2 == "Use an example":
        names = sorted(p.name for p in SAMPLES.glob("*_today.jpg"))
        src = SAMPLES / st.selectbox("Example photo", names)
    else:
        src = st.file_uploader("Plant photo", type=["jpg", "jpeg", "png"], key="vit_up")
    if src is not None and st.button("Predict + Grad-CAM", type="primary"):
        try:
            model, classes = load_vit()
        except Exception as e:
            st.error(f"Could not load the ViT weights from Hugging Face repo {HF_REPO} ({e}). "
                     f"Upload {WEIGHTS_NAME} there, or place it next to streamlit_app.py.")
            st.stop()
        rgb = to224(load_rgb(src)); mask = plant_mask(rgb)
        c1, p1, cam1, ov1 = vit_predict_cam(model, classes, rgb)
        c2, p2, _, ov2 = vit_predict_cam(model, classes, (rgb * mask[..., None]).astype(np.uint8))
        on_plant = float((cam1 * mask).sum() / (cam1.sum() + 1e-8))
        m = st.columns(3)
        m[0].metric("Original photo", c1, f"{p1*100:.0f}% confident", delta_color="off")
        m[1].metric("Test A: background removed", c2, f"{p2*100:.0f}% confident", delta_color="off")
        m[2].metric("Grad-CAM heat on the plant", f"{on_plant*100:.1f}%", f"plant covers {mask.mean()*100:.1f}% of photo", delta_color="off")
        i = st.columns(3)
        i[0].image(rgb, caption="Input photo", width="stretch")
        i[1].image(ov1, caption="Grad-CAM: original photo", width="stretch")
        i[2].image(ov2, caption="Grad-CAM: background removed (Test A)", width="stretch")
        if c1 != c2:
            st.warning("The prediction CHANGED when only the background was removed, so the ViT was using the background.")
        else:
            st.info("The prediction stayed the same for this photo. Across the unseen trials, Test A drops this ViT "
                    "from 98% to 52%.")
