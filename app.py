import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from preprocess import preprocess
from predict import load_net, top_k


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

with right:
    if img28 is None:
        st.info("Draw something on the pad.")
    else:
        results = top_k(get_net(), img28, k=3, mode=mode)
        st.metric("Prediction", results[0][0], f"{results[0][1] * 100:.1f}% sure")
        df = pd.DataFrame(results, columns=["character", "probability"]).set_index("character")
        st.bar_chart(df)
        st.write("What the brain actually sees (28x28):")
        st.image(np.kron(img28, np.ones((6, 6))), clamp=True, width=168)