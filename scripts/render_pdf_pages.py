
import pypdfium2 as pdfium
pdf = pdfium.PdfDocument("paper/flower_detect_ieee_conference.pdf")
print("PAGES", len(pdf))
for i, page in enumerate(pdf):
    img = page.render(scale=1.6).to_pil()
    img.save(f".tools/pages/page{i+1}.png")
    print(i+1, img.size)
