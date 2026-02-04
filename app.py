"""
Smart Radiology Viewer - Streamlit Web App
DICOM viewer with AI-powered report generation using Google Gemini or Groq.
"""
import os
import io
import base64
import numpy as np
import streamlit as st
import pydicom
from PIL import Image
import google.generativeai as genai
from groq import Groq

# Page configuration
st.set_page_config(
    page_title="Smart Radiology Viewer",
    page_icon="🩻",
    layout="wide"
)

# Custom CSS for enhanced aesthetics
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.5rem 0 0 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        border-radius: 8px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    .report-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #667eea;
        margin-top: 1rem;
    }
    .metadata-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


def normalize_dicom(pixel_array, window_center=None, window_width=None):
    """
    Normalize DICOM pixel array to 0-255 grayscale.
    Applies windowing/leveling if parameters provided.
    """
    img = pixel_array.astype(np.float64)
    
    # Apply windowing if parameters provided
    if window_center is not None and window_width is not None:
        img_min = window_center - window_width / 2
        img_max = window_center + window_width / 2
        img = np.clip(img, img_min, img_max)
    else:
        img_min = img.min()
        img_max = img.max()
    
    # Normalize to 0-255
    if img_max != img_min:
        img = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
    else:
        img = np.zeros_like(img, dtype=np.uint8)
    
    return img


def get_frame_count(ds):
    """Get the number of frames in a DICOM dataset."""
    pixel_array = ds.pixel_array
    pixel_array = np.squeeze(pixel_array)
    
    if len(pixel_array.shape) > 2:
        return pixel_array.shape[0]
    return 1


def dicom_to_pil(ds, frame_index=0):
    """Convert DICOM dataset to PIL Image.
    
    Args:
        ds: pydicom dataset
        frame_index: which frame to extract (0-indexed) for multi-frame DICOMs
    """
    # Get window parameters if available
    window_center = getattr(ds, 'WindowCenter', None)
    window_width = getattr(ds, 'WindowWidth', None)
    
    # Handle list values
    if isinstance(window_center, pydicom.multival.MultiValue):
        window_center = float(window_center[0])
    elif window_center is not None:
        window_center = float(window_center)
        
    if isinstance(window_width, pydicom.multival.MultiValue):
        window_width = float(window_width[0])
    elif window_width is not None:
        window_width = float(window_width)
    
    # Get pixel array and handle 3D arrays
    pixel_array = ds.pixel_array
    
    # Squeeze out any single-dimensional entries (e.g., (1, 1, 512) -> (512,))
    pixel_array = np.squeeze(pixel_array)
    
    # If still 3D (multiple frames), select the specified frame
    if len(pixel_array.shape) > 2:
        frame_index = min(frame_index, pixel_array.shape[0] - 1)
        pixel_array = pixel_array[frame_index]
    
    # Normalize pixel array
    normalized = normalize_dicom(pixel_array, window_center, window_width)
    
    # Create PIL Image
    return Image.fromarray(normalized)


def image_to_bytes(pil_image):
    """Convert PIL Image to PNG bytes in memory."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.getvalue()


RADIOLOGY_PROMPT = """You are an expert Radiologist. Analyze this medical scan and generate a professional radiology report.

Provide your response in EXACTLY this format with these section headers:

**TECHNIQUE:**
[Describe the imaging technique and views]

**FINDINGS:**
- [Finding 1]
- [Finding 2]
- [Finding 3]
- [Additional findings as needed]

**IMPRESSIONS:**
1. [Primary impression]
2. [Secondary impression]
3. [Additional impressions if any]

**RECOMMENDATIONS:**
1. [Recommendation 1]
2. [Recommendation 2]
3. [Recommendation 3 if needed]

Be concise but thorough."""


def generate_report_gemini(image_bytes, api_key):
    """Send image to Gemini API and get radiology report."""
    genai.configure(api_key=api_key)
    
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=RADIOLOGY_PROMPT
    )
    
    # Create image part for Gemini
    image_part = {
        "mime_type": "image/png",
        "data": image_bytes
    }
    
    response = model.generate_content([
        "Please analyze this medical scan and provide a comprehensive radiology report.",
        image_part
    ])
    
    return response.text


def generate_report_groq(image_bytes, api_key):
    """Send image to Groq API and get radiology report."""
    client = Groq(api_key=api_key)
    
    # Convert bytes to base64
    base64_image = base64.b64encode(image_bytes).decode('utf-8')
    
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "system",
                "content": RADIOLOGY_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please analyze this medical scan and provide a comprehensive radiology report."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        max_tokens=1500
    )
    
    return response.choices[0].message.content


def generate_pdf_report(report_text, metadata):
    """Generate a professional PDF radiology report."""
    from datetime import datetime
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    
    # Styles
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1e3c72'),
        alignment=1,  # Center
        spaceAfter=20
    )
    
    section_style = ParagraphStyle(
        'Section',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=colors.white,
        backColor=colors.HexColor('#4a5568'),
        borderPadding=8,
        spaceAfter=10,
        spaceBefore=15
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        spaceAfter=6
    )
    
    label_style = ParagraphStyle(
        'Label',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#4a5568'),
        fontName='Helvetica-Bold'
    )
    
    value_style = ParagraphStyle(
        'Value',
        parent=styles['Normal'],
        fontSize=10
    )
    
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#718096'),
        alignment=1,
        spaceBefore=20
    )
    
    # Build document content
    story = []
    
    # Title
    story.append(Paragraph("🩻 Radiology Report", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1e3c72')))
    story.append(Spacer(1, 15))
    
    # Patient Information Section
    story.append(Paragraph("Patient Information", section_style))
    
    report_date = datetime.now().strftime("%m/%d/%Y")
    study_date = metadata.get('study_date', 'N/A')
    patient_id = metadata.get('patient_id', 'N/A')
    modality = metadata.get('modality', 'N/A')
    
    # Patient info table
    patient_data = [
        [Paragraph("<b>Patient ID:</b>", label_style), Paragraph(str(patient_id), value_style),
         Paragraph("<b>Date of Study:</b>", label_style), Paragraph(str(study_date), value_style)],
        [Paragraph("<b>Modality:</b>", label_style), Paragraph(str(modality), value_style),
         Paragraph("<b>Report Date:</b>", label_style), Paragraph(report_date, value_style)],
    ]
    
    patient_table = Table(patient_data, colWidths=[1.2*inch, 1.8*inch, 1.2*inch, 1.8*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f7fafc')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 10))
    
    # Clinical Report Section
    story.append(Paragraph("Clinical Report", section_style))
    
    # Parse and format the report text
    lines = report_text.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            story.append(Spacer(1, 6))
        elif line.startswith('**') and line.endswith('**'):
            # Section header
            header_text = line.strip('*').strip(':')
            story.append(Spacer(1, 8))
            story.append(Paragraph(f"<b>{header_text}</b>", ParagraphStyle(
                'SubSection',
                parent=styles['Normal'],
                fontSize=11,
                textColor=colors.HexColor('#2d3748'),
                fontName='Helvetica-Bold',
                spaceBefore=10,
                spaceAfter=5
            )))
        elif line.startswith('- '):
            # Bullet point
            story.append(Paragraph(f"• {line[2:]}", body_style))
        elif line[0:2] in ['1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.', '9.']:
            # Numbered item
            story.append(Paragraph(line, body_style))
        else:
            story.append(Paragraph(line, body_style))
    
    story.append(Spacer(1, 15))
    
    # Signature Section
    story.append(Paragraph("Signatures", section_style))
    
    sig_data = [
        [Paragraph("<b>Radiologist:</b>", label_style), Paragraph("AI-Assisted Analysis", value_style),
         Paragraph("<b>Signature:</b>", label_style), Paragraph("_________________", value_style)],
        [Paragraph("<b>License:</b>", label_style), Paragraph("AI-RAD-2024", value_style),
         Paragraph("<b>Date:</b>", label_style), Paragraph(report_date, value_style)],
    ]
    
    sig_table = Table(sig_data, colWidths=[1.2*inch, 1.8*inch, 1.2*inch, 1.8*inch])
    sig_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f7fafc')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(sig_table)
    
    # Disclaimer
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cbd5e0')))
    story.append(Paragraph(
        "⚠️ DISCLAIMER: This report was generated using AI analysis and should be reviewed by a "
        "qualified radiologist before clinical use. AI-generated reports are intended for "
        "educational and demonstration purposes only.",
        disclaimer_style
    ))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def get_demo_file():
    """Get path to demo DICOM file."""
    demo_path = "./data/CT_small.dcm"
    if os.path.exists(demo_path):
        return demo_path
    return None


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🩻 Smart Radiology Viewer</h1>
        <p>AI-powered DICOM viewer with automated report generation</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for API key configuration
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # AI Provider selection
        ai_provider = st.radio(
            "Select AI Provider:",
            ["Gemini", "Groq (Free Alternative)"],
            help="Choose which AI to use for report generation"
        )
        
        st.divider()
        
        # API Key inputs based on provider
        gemini_key = None
        groq_key = None
        
        if ai_provider == "Gemini":
            st.markdown("**🔑 Gemini API Key**")
            # Try to get from environment/secrets first
            env_gemini = os.environ.get("GEMINI_API_KEY")
            try:
                if "GEMINI_API_KEY" in st.secrets:
                    env_gemini = st.secrets["GEMINI_API_KEY"]
            except:
                pass
            
            if env_gemini:
                st.success("✅ Key found in environment")
                gemini_key = env_gemini
                if st.checkbox("Use different Gemini key"):
                    gemini_key = st.text_input("Enter Gemini API Key:", type="password", key="gemini_input")
            else:
                gemini_key = st.text_input(
                    "Enter Gemini API Key:",
                    type="password",
                    help="Get from https://aistudio.google.com/apikey",
                    key="gemini_input"
                )
        else:
            st.markdown("**🔑 Groq API Key**")
            # Try to get from environment/secrets first
            env_groq = os.environ.get("GROQ_API_KEY")
            try:
                if "GROQ_API_KEY" in st.secrets:
                    env_groq = st.secrets["GROQ_API_KEY"]
            except:
                pass
            
            if env_groq:
                st.success("✅ Key found in environment")
                groq_key = env_groq
                if st.checkbox("Use different Groq key"):
                    groq_key = st.text_input("Enter Groq API Key:", type="password", key="groq_input")
            else:
                groq_key = st.text_input(
                    "Enter Groq API Key:",
                    type="password",
                    help="Get FREE from https://console.groq.com/keys",
                    key="groq_input"
                )
            st.info("💡 Groq is FREE with generous limits!")
        
        st.divider()
        st.markdown("### 📋 Instructions")
        st.markdown("""
        1. Upload a DICOM (.dcm) file or use the demo
        2. View the rendered image
        3. Click **Generate Report** for AI analysis
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📁 DICOM File")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload a DICOM file",
            type=["dcm"],
            help="Upload a .dcm file to view"
        )
        
        # Load DICOM data
        ds = None
        source = None
        
        if uploaded_file is not None:
            # Read uploaded file
            ds = pydicom.dcmread(uploaded_file)
            source = uploaded_file.name
        else:
            # Try demo file
            demo_path = get_demo_file()
            if demo_path:
                ds = pydicom.dcmread(demo_path)
                source = "Demo: CT_small.dcm"
                st.info("📌 Using demo file. Upload your own DICOM to replace.")
            else:
                st.warning("⚠️ No demo file found. Run `python download_sample.py` first, or upload a DICOM file.")
        
        # Display image if we have data
        if ds is not None:
            try:
                # Check for multiple frames
                frame_count = get_frame_count(ds)
                
                # Frame slider for multi-frame DICOMs
                if frame_count > 1:
                    st.info(f"📚 Multi-frame DICOM: {frame_count} frames detected")
                    frame_index = st.slider(
                        "Select Frame",
                        min_value=1,
                        max_value=frame_count,
                        value=1,
                        help=f"Browse through {frame_count} frames in this DICOM"
                    ) - 1  # Convert to 0-indexed
                else:
                    frame_index = 0
                
                pil_image = dicom_to_pil(ds, frame_index)
                
                # Caption with frame info
                if frame_count > 1:
                    caption = f"{source} (Frame {frame_index + 1}/{frame_count})"
                else:
                    caption = source
                    
                st.image(pil_image, caption=caption, use_container_width=True)
                
                # Store in session state for report generation
                st.session_state['current_image'] = pil_image
                st.session_state['current_ds'] = ds
                st.session_state['current_frame'] = frame_index
                st.session_state['total_frames'] = frame_count
                
                # Display metadata
                with st.expander("📊 DICOM Metadata"):
                    metadata = {
                        "Patient ID": getattr(ds, 'PatientID', 'N/A'),
                        "Study Date": getattr(ds, 'StudyDate', 'N/A'),
                        "Modality": getattr(ds, 'Modality', 'N/A'),
                        "Image Size": f"{ds.Rows} x {ds.Columns}",
                        "Bits Stored": getattr(ds, 'BitsStored', 'N/A'),
                        "Total Frames": frame_count,
                    }
                    for key, value in metadata.items():
                        st.markdown(f"**{key}:** {value}")
                        
            except Exception as e:
                st.error(f"Error rendering DICOM: {e}")
    
    with col2:
        st.subheader("📝 AI Analysis Report")
        
        # Determine which API key to use
        active_key = gemini_key if ai_provider == "Gemini" else groq_key
        
        # Generate Report button
        if st.button("🤖 Generate Report", use_container_width=True):
            if not active_key:
                st.error(f"Please enter your {ai_provider.split()[0]} API key in the sidebar.")
            elif 'current_image' not in st.session_state:
                st.error("Please load a DICOM image first.")
            else:
                provider_name = "Gemini" if ai_provider == "Gemini" else "Groq (Llama Vision)"
                with st.spinner(f"Analyzing scan with {provider_name}..."):
                    try:
                        image_bytes = image_to_bytes(st.session_state['current_image'])
                        if ai_provider == "Gemini":
                            report = generate_report_gemini(image_bytes, active_key)
                        else:
                            report = generate_report_groq(image_bytes, active_key)
                        st.session_state['current_report'] = report
                    except Exception as e:
                        st.error(f"Error generating report: {e}")
        
        # Display report if available
        if 'current_report' in st.session_state:
            st.markdown("""<div class="report-container">""", unsafe_allow_html=True)
            st.markdown("### 🏥 Radiology Report")
            st.markdown(st.session_state['current_report'])
            st.markdown("""</div>""", unsafe_allow_html=True)
            
            # Get metadata for download
            if 'current_ds' in st.session_state:
                ds = st.session_state['current_ds']
                metadata = {
                    'patient_id': getattr(ds, 'PatientID', 'N/A'),
                    'study_date': getattr(ds, 'StudyDate', 'N/A'),
                    'modality': getattr(ds, 'Modality', 'N/A'),
                }
            else:
                metadata = {'patient_id': 'N/A', 'study_date': 'N/A', 'modality': 'N/A'}
            
            # Generate PDF report for download
            pdf_bytes = generate_pdf_report(
                st.session_state['current_report'],
                metadata
            )
            
            # Download report button
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name="radiology_report.pdf",
                mime="application/pdf"
            )
        else:
            st.info("Click **Generate Report** to analyze the current scan with AI.")


if __name__ == "__main__":
    main()
