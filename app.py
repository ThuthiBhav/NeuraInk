import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from data import CLASSES
from preprocess import preprocess
from predict import load_net, top_k
from explain import layer_activations, heatmap_rgb, weight_image, enlarge


@st.cache_resource
def get_net():
    return load_net(os.path.join(HERE, "models", "model.npz"))


st.title("NeuraInk: draw a digit or letter")
st.caption("A neural network built from scratch with NumPy. Draw one big character.")

left, right = st.columns(2)
mode = st.radio("I'm drawing", ["Both", "Digits only", "Letters only"], horizontal=True)

with left:
    canvas = st_canvas(
        fill_color="black", stroke_width=12, stroke_color="white",
        background_color="black", height=280, width=280,
        drawing_mode="freedraw", key="pad",
    )
    st.caption("Use the trash icon under the canvas to clear it.")

img28 = preprocess(canvas.image_data) if canvas.image_data is not None else None
net = get_net()

with right:
    if img28 is None:
        st.info("Draw something on the pad.")
    else:
        results = top_k(net, img28, k=3, mode=mode)
        st.metric("Prediction", results[0][0], f"{results[0][1] * 100:.1f}% sure")
        df = pd.DataFrame(results, columns=["character", "probability"]).set_index("character")
        st.bar_chart(df)
        st.write("What the brain actually sees (28x28):")
        st.image(enlarge(img28), clamp=True, width=168)

# ---------------- the "why" panel ----------------
if img28 is not None:
    st.divider()
    st.header("Why did it predict this?")
    pred_idx = CLASSES.index(results[0][0])
    h1, h2, out = layer_activations(net, img28)

    tab1, tab2, tab3 = st.tabs(["1. Layer activations", "2. What neurons look for", "3. Pixel influence"])

    with tab1:
        st.write("Each bar is one neuron. A tall bar means it got excited by your drawing. "
                 "Most neurons stay at zero (ReLU switches them off), so only a few do the work.")
        st.write(f"**Hidden layer 1:** {int((h1 > 0).sum())} of {len(h1)} neurons active")
        st.bar_chart(pd.DataFrame({"activation": h1}))
        st.write(f"**Hidden layer 2:** {int((h2 > 0).sum())} of {len(h2)} neurons active")
        st.bar_chart(pd.DataFrame({"activation": h2}))
        st.write("**Output layer:** one bar per character (the final probabilities)")
        st.bar_chart(pd.DataFrame({"probability": out}, index=list(CLASSES)))

    with tab2:
        st.write("These are the 8 first-layer neurons that reacted most to your drawing. "
                 "Each picture shows what that neuron likes: **white** = it wants ink there, "
                 "**black** = it dislikes ink there, **gray** = it doesn't care.")
        top = np.argsort(h1)[::-1][:8]
        cols = st.columns(8)
        for col, j in zip(cols, top):
            col.image(enlarge(weight_image(net, j), 4), clamp=True,
                      caption=f"#{j}: {h1[j]:.1f}", width=70)

    with tab3:
        st.write(f"Which pixels pushed the brain toward **{results[0][0]}**? "
                 "**Red** = this pixel supports the answer, **blue** = it argues against it. "
                 "Your drawing is faintly visible underneath.")
        st.image(enlarge(heatmap_rgb(net, img28, pred_idx), 10), clamp=True, width=280)
        if len(results) > 1:
            runner = CLASSES.index(results[1][0])
            st.write(f"And toward the runner-up, **{results[1][0]}**:")
            st.image(enlarge(heatmap_rgb(net, img28, runner), 10), clamp=True, width=280)