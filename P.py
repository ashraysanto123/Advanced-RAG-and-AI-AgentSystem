###converts a pdf into text && adding HYbrid search && Metadata filtering  &&  cross encodeing  && persistant chromadb


from pypdf import PdfReader               #open PDF files and extract text from their pages.
from sentence_transformers import SentenceTransformer # convert pdf snd user questions to vector embeddings
import chromadb                #vector database----> stores chunks,embeddings,metadata and performs seminatic search
from ollama import chat              #
from rank_bm25 import BM25Okapi          #BM25 algo performs Keyword search
from sentence_transformers import CrossEncoder

model=SentenceTransformer("all-MiniLM-L6-v2")   #embedding model

reranker= CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")         #-----------> new line----->

pdfs=["doraemon.pdf","shinchan.pdf","pokemon.pdf"]

Q=int(input("Which pdf do u want to choose(1,2,3):"))

Selected_pdf=pdfs[Q-1]

allchunks=[]
allmetadata=[]
def chunk(words, chunk_size, overlap):

    chunks = []

    step = chunk_size - overlap

    if step <= 0:
        raise ValueError("Overlap must be smaller than chunk size.")

    for i in range(0, len(words), step):

        chunk_words = words[i:i + chunk_size]

        if not chunk_words:
            break

        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)

    return chunks

for pdf in pdfs:
    reader = PdfReader(pdf)    #open PDF files 
 
    #print("Number of pages : ",len(reader.pages))

    #extract text
    text=""
    for i in range(len(reader.pages)):
        page=reader.pages[i]       #Gets the current page.

        page_text=page.extract_text()

        if page_text:                        #Checks whether text was successfully extracted.
            text=text+page_text+"\n"

    words=text.split()
    chunks=chunk(words,100,20)
    print("lenght of chunks:",len(chunks))
    for i in range(len(chunks)):
        allchunks.append(chunks[i])
        allmetadata.append({
            "source" : pdf
        })
    
#print(text)

tokenized_chunks=[]

for i in range(len(allchunks)):
    tokenized_chunks.append(
        allchunks[i].lower().split()
    )

bm25=BM25Okapi(tokenized_chunks)   #creates/builds the BM25 search index using all tokenized chunks.


ques=input("ask question:")

rewrite_ques=f"""
Rewrite the following user question into a clear and specific
search query for retrieving relevant information.

Do not answer the question.
Only return the rewritten query.

User question:
{ques}

Rewritten query:
"""
response=chat(
    model="llama3.2",
    messages=[{
        "role" : "user",
        "content"  : rewrite_ques
    }]
)

rewritten_ques=response["message"]["content"]
print(rewritten_ques)

ques_embed=model.encode(rewritten_ques)



tokenized_ques=rewritten_ques.lower().split()
bm25_scores=bm25.get_scores(tokenized_ques)  #This calculates a BM25 score for every tokenized chunk based on how well that chunk matches tokenized_question.

bm25_results=[]

for i in range(len(allchunks)):
    if allmetadata[i]["source"]==Selected_pdf:
        bm25_results.append({
            "chunk" : allchunks[i],
            "score" : bm25_scores[i],
            "source" : allmetadata[i]["source"]
        })

bm25_results.sort(
    key=lambda x:x["score"],
    reverse=True
)

k=3
m=60
rank1=[]
for i in range(min(k,len(bm25_results))):
    #print(f"rank{i+1}")
    #print(bm25_results[i]["chunk"])
    #print("BM25_score:",bm25_results[i]["score"])
    rank1.append({
        "chunk" : bm25_results[i]["chunk"],
        "rank": 1/(m+i+1)
    })


embeddings=model.encode(allchunks)

client=chromadb.PersistentClient(
    path="./chroma_db"
)
collection=client.get_or_create_collection(
    name="my_documents"
)

ids=[]
metadata=[]
for i in range(len(allchunks)):
    ids.append(str(i+1))

collection.add(
    ids=ids,
    documents=allchunks,
    embeddings=embeddings.tolist(),  #converts Numpy array into regular python list
    metadatas=allmetadata
)

result=collection.query(
    query_embeddings=[ques_embed.tolist()],
    n_results=3,
    where={
        "source" : Selected_pdf
    }
)

rank2=[]
m=60
for i in range(len(result["documents"][0])):
    rank2.append({
        "chunk" : result["documents"][0][i],
        "rank" : 1/(m+i+1)
    })

ans_chunks=[]

#only BM25 results
for i in range(len(rank1)):
    p=True
    for j in range(len(rank2)):
        if(rank1[i]["chunk"]==rank2[j]["chunk"]):
            ans_chunks.append({
                "chunk" : rank1[i]["chunk"],
                "score" : rank1[i]["rank"]+rank2[j]["rank"]
            })
            p=False
    if p==True:
        ans_chunks.append({
            "chunk" : rank1[i]["chunk"],
            "score" : rank1[i]["rank"]
        })
#chroma results
for i in range(len(rank2)):
    p=True
    for j in range(len(rank1)):
        if(rank2[i]["chunk"]==rank1[j]["chunk"]):
            p=False
            break;
    if p==True:
        ans_chunks.append({
            "chunk" : rank2[i]["chunk"],
            "score" : rank2[i]["rank"]
        })


pairs=[]
for i in range(len(ans_chunks)):
    pairs.append([
        rewritten_ques,
        ans_chunks[i]["chunk"]
    ])

rerank_scores=reranker.predict(pairs)       #generating scores

for i in range(len(ans_chunks)):
    ans_chunks[i]["reranker_scores"]=rerank_scores[i]      #assigning new key in allchunks

ans_chunks.sort(
    key=lambda x:x["reranker_scores"],
    reverse=True
)

context=""

for i in range(len(ans_chunks)):
    print(f"rank{i+1}","\n")
    print(ans_chunks[i]["chunk"])
    print(ans_chunks[i]["reranker_scores"],"\n")
    context=context+ans_chunks[i]["chunk"]

print("\n")

if context=="":
    print("I don't have enough information to answer this question.")
else:
    prompt=f"""

    You are a question answering system.

    Answer the question based only on the context below.
    If the context contains a direct or partial answer, use that information to answer.
    Do not add information that is not present in the context.

    Context:
    {context}

    Question:
    {ques}
    """

    response=chat(
        model="llama3.2",
        messages=[{
            "role" : "user",
            "content" : prompt
        }]
    )

    print(response["message"]["content"])