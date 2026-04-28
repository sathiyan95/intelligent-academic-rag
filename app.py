import streamlit as st
import os
import datetime
import pandas as pd
from rag_pipeline import process_documents, answer_question, clear_vector_store, DATA_DIR, load_vector_store
from utils import inject_custom_css

# -- Page Configuration --
st.set_page_config(page_title="Academic Knowledge System", page_icon="🎓", layout="wide")
inject_custom_css() # Apply professional styling

# -- Session State Initialization --
if "activity_log" not in st.session_state:
    st.session_state.activity_log = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "stats" not in st.session_state:
    st.session_state.stats = {"questions_asked": 0, "avg_time": 0.0, "total_time": 0.0}

def log_activity(action: str):
    """Helper to keep track of recent user activity for the home dashboard."""
    timestamp = datetime.datetime.now().strftime("%I:%M %p")
    st.session_state.activity_log.insert(0, f"[{timestamp}] {action}")
    if len(st.session_state.activity_log) > 10:
        st.session_state.activity_log.pop()

# -- Sidebar Navigation --
with st.sidebar:
    st.title("🎓 Navigation")
    page = st.radio("Menu", ["Home", "Upload & Index", "Ask Questions", "Analytics", "About Project"])
    
    st.markdown("---")
    st.caption("Final Year Project\nIntelligent Academic RAG\nDeveloped locally.")

# -- Page Routing --

if page == "Home":
    st.title("Intelligent Academic Knowledge System")
    st.markdown("Welcome to the custom-built lightweight retrieval engine designed for efficient offline document analysis.")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        <div class="custom-card">
            <h3>Project Overview</h3>
            <p>This system utilizes Term Frequency-Inverse Document Frequency (TF-IDF) alongside cosine similarity to perform high-speed, fully local semantic searches across your uploaded academic PDFs.</p>
            <ul>
                <li><b>Zero Cloud Dependency</b>: All data stays on your machine.</li>
                <li><b>Lightweight Engine</b>: Runs on any hardware without GPU requirements.</li>
                <li><b>Transparent Verification</b>: Exact source attribution for every search result.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        store = load_vector_store()
        status = "🟢 Active" if store else "🔴 Empty"
        files_indexed = store["num_files"] if store else 0
        chunks_indexed = len(store["chunks"]) if store else 0
        
        st.markdown(f"""
        <div class="custom-card">
            <h3>System Status</h3>
            <p><span class="metric-label">Index State:</span> <b>{status}</b></p>
            <p><span class="metric-label">Files Indexed:</span> <b>{files_indexed}</b></p>
            <p><span class="metric-label">Data Chunks:</span> <b>{chunks_indexed}</b></p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("### Recent Activity")
    if st.session_state.activity_log:
        for log in st.session_state.activity_log:
            st.text(log)
    else:
        st.info("No recent activity. Go to 'Upload & Index' to get started!")

elif page == "Upload & Index":
    st.title("📤 Upload & Index Documents")
    st.markdown("Upload your academic PDF files here. The system will automatically chunk and vectorize the text for fast retrieval.")
    
    uploaded_files = st.file_uploader("Select PDF Files", type=["pdf"], accept_multiple_files=True)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if uploaded_files:
            st.write("### Selected Files Summary:")
            for f in uploaded_files:
                size_mb = f.size / (1024 * 1024)
                st.markdown(f"- **{f.name}** ({size_mb:.2f} MB)")
                
        if st.button("Process & Build Index", type="primary"):
            if not uploaded_files:
                st.error("Please select at least one file to upload.")
            else:
                progress_bar = st.progress(0)
                st.info("Saving files to disk...")
                
                file_paths = []
                for i, uploaded_file in enumerate(uploaded_files):
                    file_path = os.path.join(DATA_DIR, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    file_paths.append(file_path)
                    progress_bar.progress(int((i + 1) / len(uploaded_files) * 50))
                
                st.info("Extracting text and building TF-IDF index...")
                num_files, num_chunks = process_documents(file_paths)
                progress_bar.progress(100)
                
                if num_chunks > 0:
                    st.success("Successfully processed files!")
                    st.balloons()
                    log_activity(f"Indexed {num_files} files into {num_chunks} chunks.")
                else:
                    st.error("Could not extract any text. The PDFs might be scanned images or empty.")

    with col2:
        st.markdown("### Danger Zone")
        if st.button("Clear Entire Index", use_container_width=True):
            clear_vector_store()
            st.session_state.activity_log.clear()
            st.session_state.chat_history.clear()
            st.session_state.stats = {"questions_asked": 0, "avg_time": 0.0, "total_time": 0.0}
            st.success("All data cleared successfully.")
            log_activity("Cleared vector index and data.")

elif page == "Ask Questions":
    st.title("🔍 Semantic Search")
    st.markdown("Query the indexed academic database using natural language.")
    
    store = load_vector_store()
    if not store:
        st.warning("⚠️ The index is empty. Please upload documents first.")
    else:
        # Provide sample questions for better UX
        cols = st.columns(3)
        sample_q = ""
        if cols[0].button("What is the main objective?"): sample_q = "What is the main objective?"
        if cols[1].button("Explain the methodology."): sample_q = "Explain the methodology."
        if cols[2].button("What are the conclusions?"): sample_q = "What are the conclusions?"
        
        question = st.text_input("Enter your specific question:", value=sample_q)
        
        if st.button("Search Database", type="primary"):
            if not question.strip():
                st.error("Question cannot be empty.")
            else:
                with st.spinner("Calculating semantic similarities..."):
                    res = answer_question(question)
                    
                    # Update internal stats
                    st.session_state.stats["questions_asked"] += 1
                    st.session_state.stats["total_time"] += res["time_taken"]
                    st.session_state.stats["avg_time"] = round(st.session_state.stats["total_time"] / st.session_state.stats["questions_asked"], 3)
                    
                    if res["found"]:
                        st.success(f"Match found in **{res['time_taken']}s** with **{res['score']}%** relevance confidence.")
                        meta = res['source_meta']
                        
                        # Render professional source card
                        st.markdown(f"""
                        <div class="custom-card">
                            <h4>Most Relevant Excerpt</h4>
                            <p class="metric-label">Source Document: {meta['file']} (Page {meta['page']})</p>
                            <div class="source-box">{res['answer']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        log_activity(f"Searched: '{question[:30]}...' -> Match Found")
                        
                        # Save to history for exports
                        st.session_state.chat_history.insert(0, {
                            "q": question, 
                            "a": res['answer'], 
                            "meta": meta,
                            "score": res['score']
                        })
                        
                        # Provide TXT export for the current answer
                        export_text = f"Question: {question}\nAnswer Excerpt:\n{res['answer']}\nSource: {meta['file']} - Page {meta['page']}"
                        st.download_button("📥 Download Answer", data=export_text, file_name="answer.txt", mime="text/plain")
                        
                    else:
                        st.warning(f"{res['answer']} (Searched in {res['time_taken']}s)")
                        log_activity(f"Searched: '{question[:30]}...' -> No Match")

        # Render History
        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown("### Search History")
            history_text = "Academic System Search History\n============================\n\n"
            
            for item in st.session_state.chat_history:
                st.markdown(f"**Q:** {item['q']} *(Confidence: {item['score']}%)*")
                st.caption(f"Source: {item['meta']['file']} | Page: {item['meta']['page']}")
                
                history_text += f"Question: {item['q']}\nConfidence: {item['score']}%\nSource: {item['meta']['file']} (Page {item['meta']['page']})\nExcerpt: {item['a']}\n\n"
            
            st.download_button("📥 Export Full History", data=history_text, file_name="search_history.txt", mime="text/plain")

elif page == "Analytics":
    st.title("📈 System Analytics")
    st.markdown("Real-time statistics of your current session.")
    
    store = load_vector_store()
    total_files = store["num_files"] if store else 0
    total_chunks = len(store["chunks"]) if store else 0
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Uploaded Files", total_files)
    col2.metric("Indexed Chunks", total_chunks)
    col3.metric("Questions Asked", st.session_state.stats["questions_asked"])
    col4.metric("Avg Response (s)", f"{st.session_state.stats['avg_time']:.3f}")
    
    st.markdown("---")
    st.markdown("### Database Distribution Overview")
    if total_files > 0:
        # Create a simple DataFrame for the native bar chart
        df = pd.DataFrame({
            "Metric": ["Files", "Pages/Sections (Scaled)"],
            "Count": [total_files, total_chunks] 
        })
        st.bar_chart(df.set_index("Metric"))
    else:
        st.info("No data to display. Upload files to generate analytics.")

elif page == "About Project":
    st.title("ℹ️ About the Project")
    st.markdown("""
    <div class="custom-card">
        <h3>Problem Statement</h3>
        <p>Students and researchers often spend hours manually scanning dozens of academic papers to find specific methodologies or conclusions. Existing commercial AI solutions require expensive API keys and compromise data privacy by sending confidential documents to external cloud servers.</p>
        
        <h3>Objective</h3>
        <p>To develop a lightweight, fully offline Document Retrieval System using classical Natural Language Processing techniques capable of semantic search without relying on heavy machine learning models or internet connectivity.</p>
        
        <h3>Core Technologies</h3>
        <ul>
            <li><b>Python</b>: Core programming language</li>
            <li><b>Streamlit</b>: Rapid frontend development and multi-page routing</li>
            <li><b>PyPDF</b>: Robust offline PDF parsing</li>
            <li><b>Scikit-Learn (TF-IDF)</b>: Text vectorization and Cosine Similarity computations</li>
        </ul>
        
        <hr>
        
        <h3>Developer Profile</h3>
        <p><b>Name:</b> [Student Name]<br>
        <b>Course:</b> [Your Degree/Course Name]<br>
        <b>University:</b> [Your University Name]<br>
        <b>Year:</b> Final Year (2026)</p>
    </div>
    """, unsafe_allow_html=True)
