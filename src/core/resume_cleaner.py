import fitz
import re
from bs4 import BeautifulSoup


class ResumeCleaner:

    """
    Preprocess a resume and extract it text ready for use

    Methode:
        extract_text(pdf_path)  -> extracted text
        clean_for_llm(text) -> cleaned text

    """
    def extract_text(self, pdf_path:str) -> str:
        """High fidelity text extraction.
        Args:
            pdf_path: path to pdf to be parsed
        
        Return: text
        """

        text = ""
        with fitz.open(pdf_path) as doc: 
            # loop through the pages and extract the text
            for page in doc:
                text += str(page.get_text("text"))

        print("ℹ️ℹ️ℹ️ <> Text successfully extracted")
        return text

    def clean_for_llm(self, text:str) -> str:
        """
        Remove noise while Preserving linguistic context

        Args:
            text: raw text to be parsed
        Return: str
        """
        # Remove html and Xml tags
        text = BeautifulSoup(text, "html.parser").get_text()
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^\x00-\x7f]', r'', text)

        print("ℹ️ℹ️ℹ️ <> Text successfully cleaned")
        return text

    

if __name__ == "__main__":

    cleaner = ResumeCleaner()
    text = cleaner.extract_text("data/textpdf.pdf")
    cleaned_text = cleaner.clean_for_llm(text)
    print(cleaned_text)



