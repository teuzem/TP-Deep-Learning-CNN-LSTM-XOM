import os
import runpy

base = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(base, "TP NGOUMTSOP TEUZEM Yeiayel", "app_streamlit.py"), run_name="__main__")
