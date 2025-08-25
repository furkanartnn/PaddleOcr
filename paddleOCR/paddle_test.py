from pathlib import Path
from paddleocr import PPStructureV3
from pdf2image import convert_from_path

input_file = "input_pdf.pdf"
output_path = Path("./output")
pages = convert_from_path(input_file)

pipeline = PPStructureV3(
    text_recognition_model_name="en_PP-OCRv4_mobile_rec",
    use_formula=False
)

all_outputs = []  # bütün sayfaların sonuçları burada tutulacak

for i, page in enumerate(pages):
    page_path = output_path / f"page_{i}.png"
    page.save(page_path)

    output = pipeline.predict(input=str(page_path))
    all_outputs.extend(output)  # her sayfanın sonucunu listeye ekle

# Markdown birleştirme
markdown_list = []
markdown_images = []

for res in all_outputs:
    md_info = res.markdown
    markdown_list.append(md_info)
    markdown_images.append(md_info.get("markdown_images", {}))

markdown_texts = pipeline.concatenate_markdown_pages(markdown_list)

mkd_file_path = output_path / f"{Path(input_file).stem}.md"
mkd_file_path.parent.mkdir(parents=True, exist_ok=True)

with open(mkd_file_path, "w", encoding="utf-8") as f:
    f.write(markdown_texts)

# Görselleri kaydetme
for item in markdown_images:
    if item:
        for path, image in item.items():
            file_path = output_path / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(file_path)
