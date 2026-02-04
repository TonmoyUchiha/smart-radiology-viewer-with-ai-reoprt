"""
Download sample DICOM file for demo purposes.
"""
import os
import urllib.request

DATA_DIR = "./data"
SAMPLE_URL = "https://raw.githubusercontent.com/pydicom/pydicom/main/src/pydicom/data/test_files/CT_small.dcm"
OUTPUT_FILE = os.path.join(DATA_DIR, "CT_small.dcm")

def download_sample():
    """Download sample DICOM file to ./data folder."""
    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if os.path.exists(OUTPUT_FILE):
        print(f"Sample file already exists: {OUTPUT_FILE}")
        return OUTPUT_FILE
    
    print(f"Downloading sample DICOM from {SAMPLE_URL}...")
    try:
        urllib.request.urlretrieve(SAMPLE_URL, OUTPUT_FILE)
        print(f"Successfully downloaded to: {OUTPUT_FILE}")
        return OUTPUT_FILE
    except Exception as e:
        print(f"Error downloading file: {e}")
        return None

if __name__ == "__main__":
    download_sample()
