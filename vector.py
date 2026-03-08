from langchain_core import embeddings
from langchain_core import documents
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv")

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_langchain_db"


#Check if this location exists
add_documents = not os.path.exists(db_location)


#If the location doesnt exists, you prepare our data by cinverting it relevant format
if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document =  Document(
            page_content=row['Title'] + " " + row['Review'],
            metadata={"rating":row['Rating'], "date": row['Date']},
            id = str(i)
        )

        documents.append(document)
        ids.append(str(i))
    

#Initialize the Chroma vectore database
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

#If the db doesnt exists, you add the data in the vector db
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)


#You configure the retreiver
retriever = vector_store.as_retriever(
    search_kwargs={"k":5}
)