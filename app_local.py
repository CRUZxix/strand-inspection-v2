"""Local Streamlit app: upload a packet photo, get an inspection result.

v1 (fixed 5x2 grid) is the default; v2 (detector + inferred grid) is a sidebar
toggle. Runs locally with no API key.
    python -m streamlit run app_local.py
"""
import io

import pandas as pd
import streamlit as st

from src.image_io import load_image
from src.infer import inspect_packet, load_classifier, render
from src.pipeline import inspect_packet_v2, load_product, render_v2

st.set_page_config(page_title="Strand Inspection (local)", layout="wide")
st.title("Strand Inspection (local model)")


@st.cache_resource
def get_models():
    return load_classifier()


try:
    nets = get_models()
except Exception as e:
    st.error(f"No trained model found in runs/phase4/ ({e}). Run scripts/03_train.py first.")
    st.stop()

files = st.file_uploader("Packet photo(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
names = [f.name for f in (files or [])]
rotations = st.session_state.setdefault("rotations", {})

with st.sidebar:
    pipeline = st.radio("Pipeline", ["v1 (legacy 5x2)", "v2 (detector + layout)"], index=0,
                        help="v1 is the default; v2 uses the YOLO detector and inferred grid")
    st.caption(f"Model: {type(nets).__name__} (single batched pass)")
    mode = "strict"
    if pipeline.startswith("v2"):
        mode = st.selectbox("Product mode", ["strict", "flexible"], index=0,
                            help="strict checks expected count/layout; flexible judges found components")
    if pipeline.startswith("v1"):
        conf = st.slider("UNCERTAIN below confidence", 0.3, 0.95, 0.6, 0.05,
                         help="Placeholder threshold, not yet tuned.")
        st.caption("Expected strand count: 4 (GOOD). Other counts = DEFECT.")
        st.warning("Assumes an upright 2-column x 5-row packet; always reports 10 components. "
                   "Check the boxes sit on the components before trusting the counts.")
    else:
        prod = load_product("default")
        st.caption(f"v2: YOLO detector + inferred grid + v2 classifier; "
                   f"UNCERTAIN below {float(prod['uncertain_threshold']):.2f}.")
        st.caption("Auto-orientation runs when rotation is 0; manual rotation overrides it.")

    if names:
        active = st.selectbox("Rotation for file", names)
        angle = int(rotations.get(active, 0))
        st.caption(f"Rotation: {angle}°")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("↶ 90 left", key="rot_left"):
            rotations[active] = (angle + 90) % 360; st.rerun()
        if b2.button("90 right ↷", key="rot_right"):
            rotations[active] = (angle - 90) % 360; st.rerun()
        if b3.button("180", key="rot_180"):
            rotations[active] = (angle + 180) % 360; st.rerun()
        if b4.button("Reset", key="rot_reset"):
            rotations[active] = 0; st.rerun()

for f in files or []:
    st.divider()
    angle = int(rotations.get(f.name, 0))
    image = load_image(f.getvalue())
    if angle:
        image = image.rotate(angle, expand=True)  # PIL rotate is counter-clockwise
    st.caption(f"Loaded {image.width}×{image.height}, rotation {angle}° (EXIF applied once)")
    st.image(image, use_container_width=True)
    if pipeline.startswith("v2"):
        product = load_product("default" if mode == "strict" else "flexible")
        if angle:  # manual rotation wins over automatic orientation
            product = dict(product, auto_orient=False)
        with st.spinner(f"Inspecting {f.name} (v2)..."):
            res2 = inspect_packet_v2(image, product=product)
        st.caption(f"layout {res2['layout']} | detected {res2['detected_count']} | "
                   f"chosen rotation {res2.get('rotation_deg', 0)}° | "
                   f"verdict {res2['packet_verdict']} | reasons: {', '.join(res2['reasons']) or 'none'}")
        (st.success if res2["packet_verdict"] == "PASS" else st.error)(f"{f.name}: {res2['packet_verdict']}")
        st.image(render_v2(res2, image), use_container_width=True)
        st.dataframe([{k: c[k] for k in ("position", "count", "confidence", "status")}
                      for c in res2["components"]], use_container_width=True)
        continue
    with st.spinner(f"Inspecting {f.name}..."):
        out = inspect_packet(image, nets, conf)
    st.caption(f"Inference timing (ms): {out['timing_ms']}")
    (st.success if out["passed"] else st.error)(f"{f.name}: PACKET {'PASS' if out['passed'] else 'FAIL'}")
    if out["table_mode"]:
        st.caption("Yellow background detected: table-rejecting mask used.")
    st.image(render(out), use_container_width=True)

    res = out["results"]
    grid = pd.DataFrame([[next(r for r in res if r["row"] == i and r["col"] == j) for j in (1, 2)]
                         for i in range(1, 6)], index=[f"Row {i}" for i in range(1, 6)], columns=["Col 1", "Col 2"])
    st.dataframe(grid.map(lambda r: f"{r['pred']}  {r['verdict']}  ({r['conf']:.0%})"),
                 use_container_width=True)
    buf = io.BytesIO(); render(out).save(buf, "PNG")
    st.download_button("Download result image", buf.getvalue(),
                       file_name=f"{f.name.rsplit('.', 1)[0]}_result.png", mime="image/png", key=f"dl_{f.name}")
