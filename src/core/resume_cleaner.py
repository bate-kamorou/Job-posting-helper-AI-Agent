import fitz
import re
from bs4 import BeautifulSoup


class ResumeCleaner:

    """
    Preprocess a resume and extract it text so it clean and ready to be passed to the llm 

    Methode:
        extract_text(pdf_source)  -> extracted text
        clean_for_llm(text) -> cleaned text

    """

    def extract_text(self, pdf_source) -> str:
        """Exract raw text from PDF. Accepts a filpath string or an in-memory bytes buffer
        Args:
            pdf_source: path to pdf to be parsed
        """
        print("<------------- ℹ️ Resume Cleaner loaded ------------>")

        text = ""
        try:
            # check if the source is a file-like byte stream or a local file 
            if pdf_source:
                # read file buffer as bytes and open using fitz
                pdf_bytes = pdf_source.read()
                # Reset stream pointer so we can read again if needed
                if hasattr("pdf_source","seek"):
                    pdf_source.seek(0)
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                print("📄 resume succesfully load from streamlit file-like bytes")
            else:
                # open as a standard local file
                doc = fitz.open(pdf_source)
                print("🗃️ pdf file loded from local file")

            with doc: 
                # loop through the pages and extract the text
                for page in doc:
                    text += str(page.get_text("text"))
            print("ℹ️ <------------Resume Text successfully extracted from source ----------->")
        except Exception as e:
            print(f"⚠️ ERROR HAD SOME PROBLEMS LOADING PDF \n {e}")

        return text

    def clean_for_llm(self, text:str) -> str:
        """
        Cleans raw unstructured text by removing markup noise 
        while maintaining core language and context structures.

        Args:
            text: raw text to be parsed
        """
        # Remove html and Xml tags
        try:
            # Strip standard HTML/XML structures
            text = BeautifulSoup(text, "html.parser").get_text()
            # Normalize whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            # Remove non-ASCII/junk characters
            text = re.sub(r'[^\x00-\x7f]', r'', text)
            print("ℹ️ <----------- Text successfully cleaned -------------->")
        except Exception as e:
            print(f"⚠️ ERROR PARSING THE PDF \n {e}")
        return text

    

if __name__ == "__main__":

    cleaner = ResumeCleaner()
    text = cleaner.extract_text("data/kamorou ai agents resume  (1).pdf")
    cleaned_text = cleaner.clean_for_llm(text)
    print(cleaned_text)



