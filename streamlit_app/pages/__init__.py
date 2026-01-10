# streamlit_app/pages/__init__.py
# Make the page modules importable
import sys
import os

# Add the parent directory to Python's module path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import the modules directly - using simplified versions
from streamlit_app.pages.home import show
from streamlit_app.pages.analysis_simple import show as show_analysis
from streamlit_app.pages.classification_simple import show as show_classification
from streamlit_app.pages.visualization_simple import show as show_visualization

# For easier access, create aliases
home = sys.modules['streamlit_app.pages.home']
analysis = sys.modules['streamlit_app.pages.analysis_simple']
visualization = sys.modules['streamlit_app.pages.visualization_simple']
classification = sys.modules['streamlit_app.pages.classification_simple']