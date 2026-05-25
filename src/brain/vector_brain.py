import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
from langchain_core.documents import Document
from datetime  import datetime
from dotenv import load_dotenv




# load  apikeys to global variabels
load_dotenv(dotenv_path=".env")

google_api_key = os.getenv("GOOGLE_API_KEY")

# check if the key loaded
if google_api_key:
    print(f"api key sucessfully loaded {google_api_key[:4]}")
else:
    ("error api key not found")

PERSIST_DIR  = "./chroma_db"

class Vector_Brain:
    """
    chuncking and embedding
    Args:
        persist_directory: the stored vector to retrieve from as the knowlegde brain 
    """
    def  __init__(self, persist_directory:str=PERSIST_DIR) -> None:
        self.embeddings  = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.persist_dir = persist_directory

        # initializing and parameterize the text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
            )
        # self.text_splitter = SemanticChunker(embeddings=self.embeddings,   
        #                                 breakpoint_threshold_type="percentile")

        ##### load the vector_db
        self.vector_db = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings
        )
    
    def process_and_store(self, cleaned_text:str, source_name:str="Resume" , type:str="career_history") -> Chroma :
        """
        Chunk text sementically and store it with high - fidelity metadata

        Args:
            cleaned_text: text preprocessed ready to be embedded
            source_name:  source name to be used as metadata
            type:  reference type of the source data

        """
        # Break the  cleaned data into chunks using the initialized text splitter 
        chunks  = self.text_splitter.create_documents([cleaned_text])
        print("ℹ️<======================Chunks created==========================>")
        
        # Add time to metadata
        update_time = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Add matadatas  for explainability
        for id , doc in enumerate(chunks):
            doc.metadata = {
                "source":source_name,
                "chunck_id":id,
                "type": type,
                "last_updated":update_time
            }
        print("ℹ️ <==================Matadata added=======================>")

        # create/update embedding to a presistent vector store
        self.vector_db = Chroma.from_documents(
            documents=chunks,
            persist_directory=self.persist_dir,
            embedding=self.embeddings
        )

        print("ℹ️ <======================Vector  store created ===================>")

        return self.vector_db
    
    def get_vector_db(self):
        print("ℹ️ <===============Calling the vector store======================>")
        return self.vector_db

    

if __name__ == "__main__":

    from pathlib import Path    
    import sys
    root_path_1 = Path(__file__).resolve().parent.parent
    sys.path.append(str(root_path_1))
    from  core.resume_cleaner import ResumeCleaner  

    cleaner = ResumeCleaner()
    text = cleaner.extract_text("data/kamorou ai agents resume  (1).pdf")
    cleaned_text = cleaner.clean_for_llm(text)
    # print(cleaned_text)

    # Instatinate the Vector brain class
    vector_embed = Vector_Brain(persist_directory=PERSIST_DIR)

    # Chunk, Embed and store the cleaned text with  metadatas
    vector_embed.process_and_store(cleaned_text=cleaned_text, source_name="Ai agent resumer", type="career path")


