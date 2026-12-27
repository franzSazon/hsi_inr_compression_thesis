"""Interactive summary of the thesis. Run from the repository folder: streamlit run app/streamlit_app.py"""
import streamlit as st

from common import SHOW_PAPAYA_IMAGES

st.set_page_config(page_title="Compressing hyperspectral papaya images", page_icon=":material/grain:", layout="wide")

pages = [st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True)]
if SHOW_PAPAYA_IMAGES:
    pages += [st.Page("views/decode.py", title="Decode a papaya", icon=":material/image:"),
              st.Page("views/compare.py", title="Compare methods", icon=":material/compare:")]
pages += [st.Page("views/classification.py", title="Classification", icon=":material/category:"),
          st.Page("views/cross_test.py", title="Cross test", icon=":material/swap_horiz:")]
page = st.navigation(pages)
with st.sidebar:
    st.caption("Undergraduate thesis in progress, BS Data Science, University of the Philippines Mindanao.")
    st.caption("Franz Jerick T. Sazon")
page.run()
