import os
import shutil
import zipfile
from pathlib import Path

template_path = Path(r"C:\Users\Tamim\Documents\conference-template-letter.docx")
temp_dir = Path("paper/temp_template")
normalized_template = Path("paper/normalized_template.docx")

if temp_dir.exists():
    shutil.rmtree(temp_dir)
temp_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(template_path, 'r') as zin:
    zin.extractall(temp_dir)

# Replace in ALL files, including .rels and .xml
for p in temp_dir.rglob("*"):
    if p.is_file():
        try:
            text = p.read_text(encoding='utf-8', errors='ignore')
            orig = text
            text = text.replace("http://purl.oclc.org/ooxml/officeDocument/relationships/", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/")
            text = text.replace("http://purl.oclc.org/ooxml/officeDocument/relationships", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
            text = text.replace("http://purl.oclc.org/ooxml/wordprocessingml/main", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
            text = text.replace("http://purl.oclc.org/ooxml/drawingml/main", "http://schemas.openxmlformats.org/drawingml/2006/main")
            text = text.replace("http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing", "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing")
            text = text.replace('w:val="start"', 'w:val="left"')
            text = text.replace('w:val="end"', 'w:val="right"')
            if text != orig:
                p.write_text(text, encoding='utf-8')
        except Exception as e:
            pass

with zipfile.ZipFile(normalized_template, 'w', zipfile.ZIP_DEFLATED) as zout:
    for p in temp_dir.rglob("*"):
        if p.is_file():
            zout.write(p, p.relative_to(temp_dir))

shutil.rmtree(temp_dir)
print("Updated normalized_template.docx")
