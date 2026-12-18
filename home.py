import streamlit as st

pages = st.navigation(
    [
        st.Page("app.py", title="Video Mind", default=True),
        st.Page("meeting/meet_app.py", title="Meet Mind"),
    ],
    position="top",
)
pages.run()
