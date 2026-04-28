import streamlit as st

def inject_custom_css():
    """Injects custom CSS to make the Streamlit app look professional and modern."""
    st.markdown("""
        <style>
            /* Main background color */
            .main {
                background-color: #f8fafc;
            }
            
            /* Clean up button styles */
            .stButton>button {
                border-radius: 6px;
                font-weight: 500;
                transition: all 0.2s ease-in-out;
            }
            .stButton>button:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            }
            
            /* Custom Card Style for Dashboard */
            .custom-card {
                background-color: #ffffff;
                padding: 24px;
                border-radius: 12px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
                margin-bottom: 20px;
                border: 1px solid #e2e8f0;
            }
            
            /* Typography improvements */
            .metric-label {
                font-size: 13px;
                color: #64748b;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                font-weight: 600;
            }
            
            /* Source preview box */
            .source-box {
                background-color: #f1f5f9;
                padding: 16px;
                border-left: 4px solid #3b82f6;
                border-radius: 4px;
                margin-top: 12px;
                font-family: 'Consolas', monospace;
                white-space: pre-wrap;
                font-size: 14px;
                line-height: 1.5;
                color: #334155;
            }
            
            /* Hide Streamlit default hamburger menu and footer for a cleaner look */
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            
        </style>
    """, unsafe_allow_html=True)
