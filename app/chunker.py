import fitz
import os

class Chunker:
    def __init__(self):
        # set paths for where data lives and where to save chunks
        self.chunk_dir = os.path.join(os.path.dirname(__file__), "..", "chunks")
        self.data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        os.makedirs(self.chunk_dir, exist_ok=True)

    def chunk_pdf(self, pdf_path):
        # open the pdf and get the base filename (no extension)
        doc = fitz.open(pdf_path)
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        chunks = []

        for page_num in range(len(doc)):
            page = doc[page_num]

            # grab text from page and save it as a text chunk
            text = page.get_text().strip()
            if text:
                chunks.append({
                    "type": "text",
                    "content": text,
                    "page": page_num + 1,
                    "file": base_name
                })

            # loop over all embedded images on this page
            for img_index, img in enumerate(page.get_images(full=True)):
                xref = img[0]  # unique id for this image inside the pdf
                pix = fitz.Pixmap(doc, xref)  # load the image pixels into memory

                # convert to RGB if CMYK or has alpha channel, otherwise saving breaks
                if pix.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)

                # save image to chunks folder with a descriptive name
                img_filename = f"{base_name}_p{page_num + 1}_img{img_index}.png"
                img_path = os.path.join(self.chunk_dir, img_filename)
                pix.save(img_path)

                chunks.append({
                    "type": "image",
                    "content": img_path,
                    "page": page_num + 1,
                    "file": base_name
                })

        doc.close()
        return chunks


    def chunk_all_pdfs(self):
        all_chunks = []
        # only pick up pdf files, ignore anything else in data/
        files = [f for f in os.listdir(self.data_dir) if f.endswith(".pdf")]

        for file in files:
            file_path = os.path.join(self.data_dir, file)
            print(f"chunking: {file}")
            chunks = self.chunk_pdf(file_path)

            text_count = sum(1 for c in chunks if c["type"] == "text")
            image_count = sum(1 for c in chunks if c["type"] == "image")
            print(f" {text_count} text chunks, {image_count} images")

            all_chunks.extend(chunks)

        print("total chunks: ", len(all_chunks))
        return all_chunks

    ## below is for saving full slide as a image
    def chunk_pdf_page_render(self, pdf_path):
        # same as chunk_pdf but renders the whole page as one image
        # better for slides since shapes/arrows are not extracted individually
        doc = fitz.open(pdf_path)
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        chunks = []

        for page_num in range(len(doc)):
            page = doc[page_num]

            # still grab text separately for text-based retrieval
            text = page.get_text().strip()
            if text:
                chunks.append({
                    "type": "text",
                    "content": text,
                    "page": page_num + 1,
                    "file": base_name,
                })

            # render the full slide as a single image at 150 dpi
            pix = page.get_pixmap(dpi=150)
            img_filename = f"{base_name}_p{page_num + 1}.png"
            img_path = os.path.join(self.chunk_dir, img_filename)
            pix.save(img_path)

            chunks.append({
                "type": "image",
                "content": img_path,
                "page": page_num + 1,
                "file": base_name,
            })

        doc.close()
        return chunks


    def chunk_all_pdfs_page_render(self):
        all_chunks = []
        files = [f for f in os.listdir(self.data_dir) if f.endswith(".pdf")]

        for file in files:
            file_path = os.path.join(self.data_dir, file)
            print(f"chunking: {file}")
            chunks = self.chunk_pdf_page_render(file_path)

            text_count = sum(1 for c in chunks if c["type"] == "text")
            image_count = sum(1 for c in chunks if c["type"] == "image")
            print(f" {text_count} text chunks, {image_count} images")

            all_chunks.extend(chunks)

        print("total chunks: ", len(all_chunks))
        return all_chunks


if __name__ == "__main__":
    chunker = Chunker()
    chunks = chunker.chunk_all_pdfs()
