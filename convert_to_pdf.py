#!/usr/bin/env python3
"""
Convert DOCUMENTATION.md to PDF using fpdf2 with proper unicode handling
"""
from fpdf import FPDF
from pathlib import Path
import re

class MarkdownPDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_page()
        # Use a Unicode font that supports special characters
        self.set_font("Helvetica", size=10)
        self.set_auto_page_break(auto=True, margin=12)
        self.set_title("Loan Approval Pipeline - Complete Build Guide")
        
    def footer(self):
        self.set_y(-10)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")
        
    def add_title(self, title):
        self.add_page()
        self.set_font("Helvetica", "B", 20)
        self.set_text_color(26, 115, 232)
        self.cell(0, 15, clean_text(title), ln=True, align="C")
        self.ln(10)
        self.set_text_color(0, 0, 0)
        
    def add_section(self, title):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(26, 115, 232)
        self.ln(3)
        self.cell(0, 8, clean_text(title), ln=True)
        self.ln(2)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        
    def add_subsection(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(31, 111, 235)
        self.ln(2)
        self.cell(0, 7, clean_text(title), ln=True)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        self.ln(1)
        
    def add_paragraph(self, text):
        text = clean_text(text)
        if text:
            self.set_font("Helvetica", "", 10)
            self.multi_cell(0, 4, text)
            self.ln(1)
        
    def add_code_block(self, code_text):
        self.ln(1)
        self.set_fill_color(240, 240, 240)
        self.set_text_color(0, 0, 0)
        self.set_font("Courier", "", 8)
        
        lines = code_text.strip().split('\n')
        for line in lines[:40]:  # Limit lines to avoid overflow
            cleaned = clean_text(line[:100])
            self.cell(0, 4, cleaned, ln=True, fill=True)
        
        if len(lines) > 40:
            self.cell(0, 4, "[... more lines ...]", ln=True, fill=True)
            
        self.set_text_color(0, 0, 0)
        self.ln(1)

def clean_text(text):
    """Clean text to remove unsupported Unicode characters"""
    # Replace em-dashes with hyphens
    text = text.replace('—', '-')
    text = text.replace('–', '-')
    # Replace smart quotes with regular quotes
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    # Remove other problematic characters
    text = text.replace('✓', '[OK]')
    text = text.replace('✅', '[OK]')
    text = text.replace('●', '*')
    text = text.replace('○', '-')
    # Encode and decode to ASCII, replacing problematic chars
    try:
        return text.encode('latin-1', errors='replace').decode('latin-1')
    except:
        return ''.join(c if ord(c) < 256 else '?' for c in text)

# Read markdown file
md_file = Path("DOCUMENTATION.md")
if not md_file.exists():
    print(f"Error: {md_file} not found")
    exit(1)

print("Reading documentation...")
with open(md_file, 'r', encoding='utf-8') as f:
    content = f.read()

print("Creating PDF...")
pdf = MarkdownPDF()

# Add title page
pdf.add_title("Loan Approval Classification Pipeline")

# Parse markdown and add to PDF
lines = content.split('\n')
i = 0
in_code = False
code_block = []

while i < len(lines):
    line = lines[i]
    
    # Code blocks
    if line.strip().startswith('```'):
        if in_code:
            # End code block
            if code_block:
                pdf.add_code_block('\n'.join(code_block))
            code_block = []
            in_code = False
        else:
            # Start code block
            in_code = True
            code_block = []
    elif in_code:
        code_block.append(line)
    # Main title (skip, use our own)
    elif line.startswith('# ') and not line.startswith('## '):
        pass
    # Section headers (h2)
    elif line.startswith('## '):
        title = line.replace('## ', '', 1).strip()
        pdf.add_section(title)
    # Subsection headers (h3)
    elif line.startswith('### '):
        title = line.replace('### ', '', 1).strip()
        pdf.add_subsection(title)
    # Additional headers (h4+)
    elif line.startswith('#### '):
        title = line.replace('#### ', '', 1).strip()
        pdf.add_subsection(title)
    # Regular paragraphs
    elif line.strip() and not line.startswith('|') and not line.startswith('['):
        pdf.add_paragraph(line.strip())
        
    i += 1

# Save PDF
pdf_file = Path("LOAN_APPROVAL_PIPELINE_BUILD_GUIDE.pdf")
pdf.output(str(pdf_file))

file_size = pdf_file.stat().st_size
print(f"\n[SUCCESS] PDF created!")
print(f"  File: {pdf_file.name}")
print(f"  Size: {file_size / 1024:.1f} KB")
print(f"  Path: {pdf_file.absolute()}")
