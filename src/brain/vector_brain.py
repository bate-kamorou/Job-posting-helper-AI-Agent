import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
# from langchain_core.documents import Document
from datetime  import datetime
from dotenv import load_dotenv
from  src.core.resume_cleaner import ResumeCleaner




# load  apikeys to global variabels
load_dotenv(dotenv_path=".env")

google_api_key = os.getenv("GOOGLE_API_KEY")

# check if the key loaded
if google_api_key:
    print(f"api key sucessfully loaded ")
else:
    raise(ConnectionError)

PERSIST_DIR  = "./ai-agent-resume_db_2"

class Vector_Brain(ResumeCleaner):
    """
    Dynamic ingestion pipeline that converts cleaned resume texts
    into vector by chunking and embedding the texts, every user session is isolated
    to avoid data injection.
    Args:
        persist_directory: the persisting path to store and retrieve the vector store from as the knowlegde brain 
    """
    def __init__(self, persist_directory:str=PERSIST_DIR) -> None:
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

        ##### get/load the persisted  vectors for the vector store 
        self.vector_db = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings

        )

    def get_clean_resume(self, uploaded_resume):
        """
        preprocess the uploaded pdf resume to clean text 
        """
        # initialise the resumer cleaner
        resumer_cleaner = ResumeCleaner()
        # extract pdf text
        extracted_text = resumer_cleaner.extract_text(uploaded_resume)
        if extracted_text: 
            print("ℹ️ <--------- CALLED RESUME CLEANER FROM VECTOR BRAIN RESUME SUCCESSFULLY LOADED AND EXTRACTED ----------> ") 
        else:
            print("❌ <----------- ERROR LOADING AND EXTRACTING THE RESUME FORM THE VECTOR BRAIN CALL -------------->")
        # clean the extracted so it is ready to be embedded
        clean_resume_text = resumer_cleaner.clean_for_llm(extracted_text)
        if clean_resume_text:
            print("ℹ️ <--------- CALLED RESUME CLEANER FROM VECTOR BRAIN RESUME SUCCESSFULLY  CLEANED ----------> ")
        else:
            print("⚠️ <---------- ERROR CLEANING THE RESUME FROM THE VECTOR BRAIN CALL ------------------->")

        return clean_resume_text
    
    def process_and_store(self, uploaded_resume, source_name:str="Resume" , type:str="career_history") -> Chroma :
        """
        Chunk text sementically and store it with high - fidelity metadata
        Args:
            uploaded_resume: resume uploded to be clean and embedded 
            source_name:  source name to be used as metadata
            type:  reference type of the source data

        """
        cleaned_resume = self.get_clean_resume(uploaded_resume=uploaded_resume)
        if cleaned_resume:
            print("<======================RESUME LOADED, EXTRACTED AND CLEANED===================> ")
            # Break the  cleaned data into chunks using the initialized text splitter 
            try:
                chunks  = self.text_splitter.create_documents([cleaned_resume])
                print("ℹ️<====================== TEXT CHUNKS SUCCESSFULLY CREEATED ==========================>")
            except:
                print("❌ <===================== ERROR UNABLE TO CREATE CHUNKS FROM  THE TEXT ============>")
        else:
            print("⚠️<------------ ERROR GETTING THE CLEAN RESUMER --------------> ")

        # Add time to metadata
        update_time = datetime.now().strftime("%Y-%m-%d-%H:%M")

        # Add matadatas for explainability
        for id, doc in enumerate(chunks):
            doc.metadata = {
                "source":source_name,
                "chunck_id":id,
                "type": type,
                "last_updated":update_time
            }
        print("ℹ️ <================== METADATA ADDED TO CHUNKS =======================>")

        # create/update embedding to a presistent vector store
        self.vector_db = Chroma.from_documents(
            documents=chunks,
            persist_directory=self.persist_dir,
            embedding=self.embeddings
        )

        print("ℹ️ <====================== VECTOR STORE CREATED ===================>")

        return self.vector_db
    
    def get_vector_db(self):
        """
        LOAD THE PRESISTED VECTOR STORE
        """

        print("ℹ️ <===============LOADING THE PERSISTED VECTOR STORE======================>")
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
    vector_embed.process_and_store(uploaded_resume=cleaned_text, source_name="Ai agent resumer", type="career path")


