import fitz  # PyMuPDF
import json
import os
import re
import glob
from typing import List, Dict, Any

# ================= CONFIGURATION =================
INPUT_FOLDER = r"dataset"
OUTPUT_FILE = "rag_dataset_with_links_Now_produced_here@1838.json"
MAX_CHUNK_SIZE = 1024
MIN_CHUNK_SIZE = 50

# 1. BLOCKLIST: Files to strictly ignore (Police/Admin SOPs) to prevent "Persona Bleed"


# 2. URL MAPPING: Map filenames to official government URLs
PDF_URL_MAPPING = {
    "National Cybercrime Reporting.pdf": "https://meity.gov.in/NCII_SOP.pdf",
    "Cybercrime reporting portal.pdf": "https://cybercrime.gov.in/Webform/FAQ.aspx"
}
# =================================================

def clean_text(text: str) -> str:
    """Standardizes text, fixes broken words, and removes common PDF noise."""
    # Fix hyphens at end of lines (e.g., "cyber-\ncrime" -> "cybercrime")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    # Replace newlines with spaces
    text = text.replace('\n', ' ')
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_links_and_emails(text: str) -> List[str]:
    """
    Finds URLs AND Email addresses in the text.
    """
    # Regex for URLs (http/https/www)
    url_pattern = r'(https?://[^\s]+|www\.[^\s]+)'
    # Regex for Emails
    email_pattern = r'[\w\.-]+@[\w\.-]+\.\w+'
    
    links = re.findall(url_pattern, text)
    emails = re.findall(email_pattern, text)
    
    # Combine and clean punctuation (e.g., "google.com.")
    all_items = links + emails
    return [item.rstrip('.,;)') for item in all_items]

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """Extracts raw text blocks from PDF."""
    doc = fitz.open(pdf_path)
    all_blocks = []
    
    for page_num, page in enumerate(doc):
        blocks = page.get_text("blocks")
        for block in blocks:
            if block[6] == 0:  # Text block
                raw_text = block[4]
                cleaned_text = clean_text(raw_text)
                if len(cleaned_text) < 5: continue

                all_blocks.append({
                    "text": cleaned_text,
                    "page": page_num + 1
                })
    doc.close()
    return all_blocks

def extract_text_from_txt(txt_path: str) -> List[Dict[str, Any]]:
    """
    Reads simple text files (like the social media contacts list).
    Treats the whole file as Page 1.
    """
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Clean the text
        cleaned_text = clean_text(content)
        
        return [{
            "text": cleaned_text,
            "page": 1
        }]
    except Exception as e:
        print(f"Error reading TXT file: {e}")
        return []

def create_semantic_chunks(blocks: List[Dict[str, Any]], filename: str) -> List[Dict[str, Any]]:
    """Merges blocks into chunks and extracts links/emails."""
    chunks = []
    current_chunk_text = ""
    start_page = blocks[0]['page'] if blocks else 1
    
    sentence_endings = re.compile(r'(?<=[.?!])\s')

    for block in blocks:
        block_text = block['text']
        block_page = block['page']

        potential_text = (current_chunk_text + " " + block_text).strip()

        if len(potential_text) <= MAX_CHUNK_SIZE:
            current_chunk_text = potential_text
            if not current_chunk_text: start_page = block_page
        else:
            # --- OVERFLOW LOGIC ---
            match = None
            for match in sentence_endings.finditer(current_chunk_text): pass
            
            if match:
                split_index = match.end()
                chunk_payload = current_chunk_text[:split_index].strip()
                remainder = current_chunk_text[split_index:].strip()
                next_chunk_start_text = (remainder + " " + block_text).strip()
            else:
                chunk_payload = current_chunk_text
                next_chunk_start_text = block_text

            if len(chunk_payload) >= MIN_CHUNK_SIZE:
                # Extract Links AND Emails
                found_links = extract_links_and_emails(chunk_payload)
                
                chunks.append({
                    "text": chunk_payload,
                    "source_page": start_page,
                    "found_links": found_links 
                })

            current_chunk_text = next_chunk_start_text
            start_page = block_page

    # Add final chunk
    if len(current_chunk_text) >= MIN_CHUNK_SIZE:
        found_links = extract_links_and_emails(current_chunk_text)
        chunks.append({
            "text": current_chunk_text,
            "source_page": start_page,
            "found_links": found_links
        })

    return chunks

def process_documents():
    final_dataset = []
    
    # 3. SCAN BOTH PDF AND TXT FILES
    pdf_files = glob.glob(os.path.join(INPUT_FOLDER, "*.pdf"))
    txt_files = glob.glob(os.path.join(INPUT_FOLDER, "*.txt"))
    all_files = pdf_files + txt_files
    
    if not all_files:
        print(f"No files found in {INPUT_FOLDER}")
        return

    print(f"Found {len(all_files)} files. Starting processing...")
    global_id_counter = 1

    for file_path in all_files:
        filename = os.path.basename(file_path)

        
        

        print(f"Processing: {filename}...")

        try:
            # Route to correct extractor
            blocks = []
            if filename.lower().endswith('.pdf'):
                blocks = extract_text_from_pdf(file_path)
            elif filename.lower().endswith('.txt'):
                blocks = extract_text_from_txt(file_path)
            
            if not blocks:
                print(f"  Warning: No text found in {filename}")
                continue
            
            # Chunking Logic (Same for both)
            raw_chunks = create_semantic_chunks(blocks, filename)
            source_url = PDF_URL_MAPPING.get(filename, filename)

            for chunk in raw_chunks:
                # Custom citation format
                citation_str = f"【Page {chunk['source_page']}†{filename}】"
                
                formatted_chunk = {
                    "id": global_id_counter,
                    "text": chunk['text'],
                    "source_page": chunk['source_page'],
                    "source_pdf": filename,
                    "source_url": source_url,
                    "citation": citation_str,
                    "found_links": chunk['found_links'] 
                }
                final_dataset.append(formatted_chunk)
                global_id_counter += 1
                
        except Exception as e:
            print(f"  ❌ Error processing {filename}: {e}")

    # Save Master JSON
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, ensure_ascii=False, indent=4)
    
    print(f"\n✅ Success! Saved {len(final_dataset)} chunks to {OUTPUT_FILE}")
    
    # Preview
    if final_dataset:
        print("\n--- Example Chunk with Links/Emails ---")
        chunks_with_links = [c for c in final_dataset if c['found_links']]
        if chunks_with_links:
            print(json.dumps(chunks_with_links[0], indent=4))
        else:
            print(json.dumps(final_dataset[0], indent=4))

if __name__ == "__main__":
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        print(f"Created folder '{INPUT_FOLDER}'. Please put your PDFs and TXT files there.")
    else:
        process_documents()