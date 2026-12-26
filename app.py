from pathlib import Path
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Lyric Match", page_icon="🎧")
folder = Path(__file__).parent
catalog = folder / "songs.csv"
matrix = folder / "tfidf_matrix.npz"

@st.cache_resource
def load_data(version):
    songs = pd.read_csv(catalog, keep_default_na=False, dtype=str)
    x = load_npz(matrix).tocsr()
    if len(songs) != x.shape[0] or not {"artist","song"} <= set(songs.columns) or len(songs)<2:
        raise ValueError("Export both files again from the same notebook run.")
    return songs, x

st.title("🎧 Lyric Match")
st.write("Choose a track to find songs that share its vocabulary.")
if not (catalog.exists() and matrix.exists()):
    st.error("Extract the entire ZIP, including songs.csv and tfidf_matrix.npz, beside app.py.")
    st.stop()
version = (catalog.stat().st_mtime_ns, matrix.stat().st_mtime_ns)
try:
    songs, x = load_data(version)
except Exception as error:
    st.error(f"Could not read your export. {error}")
    st.stop()
labels = songs.song + " — " + songs.artist
duplicates = labels.duplicated(keep=False)
labels.loc[duplicates] += " · row " + labels.index[duplicates].astype(str)
st.caption(f"{len(songs):,} tracks  ·  {x.shape[1]:,} word features")
default = songs.index[(songs.song=="Fine China") & (songs.artist=="Chris Brown")]
selected = st.selectbox("Search by song or artist", labels.tolist(), index=int(default[0]) if len(default) else 0)
idx = labels.tolist().index(selected)
limit = st.slider("Number of recommendations", 1, 10, 5)
scores = cosine_similarity(x[idx], x).ravel()
scores[idx] = -1
result = songs[["song","artist"]].assign(similarity=scores)
result = result[result.similarity > 0].nlargest(limit, "similarity")
st.subheader("Closest matches")
if result.empty:
    st.info("No shared terms found. Try another track.")
else:
    st.dataframe(result, hide_index=True, width="stretch", column_config={
        "song":"Song", "artist":"Artist",
        "similarity":st.column_config.ProgressColumn("Cosine similarity",min_value=0,max_value=1,format="%.4f")})
    st.caption("Higher scores mean closer vocabulary matches. Only positive scores are shown.")
