# 🩻 Smart Radiology Viewer

AI-powered DICOM medical image viewer with automated radiology report generation using **Google Gemini** or **Groq (Llama 4 Vision)**.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Click_Here-success?style=for-the-badge)](https://tonmoysaipacs.streamlit.app/)

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![AI](https://img.shields.io/badge/AI_Powered-00D09C?style=for-the-badge&logo=google&logoColor=white)

---

## ✨ Features

- **📁 DICOM Viewer** - Upload and view `.dcm` medical imaging files
- **🎨 Auto Windowing** - Intelligent pixel normalization with window/level adjustment
- **🤖 AI Analysis** - Generate comprehensive radiology reports using:
  - Google Gemini 2.0 Flash
  - Groq Llama 4 Scout Vision (Free!)
- **📄 PDF Export** - Download professional radiology reports as PDF
- **📊 Metadata Display** - View patient ID, study date, modality, and more

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/smart-radiology-viewer.git
cd smart-radiology-viewer
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Sample DICOM (Optional)

```bash
python download_sample.py
```

### 4. Run the App

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🔑 API Key Setup

### Option 1: Groq (Recommended - Free)

1. Go to [console.groq.com/keys](https://console.groq.com/keys)
2. Create a free account and generate an API key
3. Paste the key in the sidebar when prompted

### Option 2: Google Gemini

1. Go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Create an API key
3. Paste the key in the sidebar when prompted

### Option 3: Environment Variables

```bash
# Windows
set GEMINI_API_KEY=your_key_here
set GROQ_API_KEY=your_key_here

# Linux/Mac
export GEMINI_API_KEY=your_key_here
export GROQ_API_KEY=your_key_here
```

---

## 📋 Report Format

The AI generates structured radiology reports with:

- **Technique** - Imaging methodology description
- **Findings** - Detailed observations
- **Impressions** - Clinical conclusions
- **Recommendations** - Suggested follow-up actions

Downloaded PDFs include patient information, signatures section, and medical disclaimer.

---

## 📁 Project Structure

```
smart-radiology-viewer/
├── app.py                 # Main Streamlit application
├── download_sample.py     # Demo DICOM file downloader
├── requirements.txt       # Python dependencies
├── README.md
└── data/
    └── CT_small.dcm       # Sample DICOM file
```

---

## 🛠️ Technologies

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| DICOM Processing | pydicom |
| Image Processing | NumPy, Pillow |
| AI Models | Google Gemini, Groq Llama 4 |
| PDF Generation | ReportLab |

---

## ⚠️ Disclaimer

> **This application is for educational and demonstration purposes only.** AI-generated radiology reports should be reviewed by a qualified radiologist before any clinical use. Do not use this tool for actual medical diagnosis.

---

## 📄 License

MIT License - feel free to use and modify for your projects.

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

---

Made with ❤️ using Streamlit and AI
