"""Interactive summary of the thesis. Run from the repository folder: streamlit run app/streamlit_app.py"""
import streamlit as st

from common import SHOW_PAPAYA_IMAGES, STYLE

st.set_page_config(page_title="Compressing hyperspectral papaya images", page_icon=":material/grain:", layout="wide")

pages = [st.Page("views/overview.py", title="Overview", default=True)]
if SHOW_PAPAYA_IMAGES:
    pages += [st.Page("views/decode.py", title="Decode a papaya"),
              st.Page("views/compare.py", title="Compare methods")]
pages += [st.Page("views/classification.py", title="Classification"),
          st.Page("views/cross_test.py", title="Cross test")]
page = st.navigation(pages, position="top")
st.html(STYLE)
page.run()
st.divider()
st.caption("Franz Jerick T. Sazon. Undergraduate thesis in progress, BS Data Science, University of the Philippines Mindanao.  \n"
           "Papaya images from the dataset of Garillos-Manliguez and Chiang, 2021, shown with permission.")
