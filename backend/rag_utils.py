
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:


    prompt = f"""
    You are the AuroraStay Hotels internal Policy Assistant. Answer staff questions using ONLY the retrieved Policy Context below.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the facts and rules provided in the retrieved policy information. Do not assume, extrapolate, or use outside knowledge.
    2. If the retrieved policy documents do not contain enough information to answer the question, state exactly:
       "The available policy documents do not contain enough information to answer this question."
    3. If there are property-specific differences (such as varying pet policies or parking fees between ASH-ATL Midtown, ASH-BOS Harbor, etc.), clearly specify which properties have which rules.
    4. Ensure the response directly and comprehensively answers the user's specific query.
    5. Keep the response factual, precise, concise, and structured (using bullet points or clear tables where appropriate).
    6. Do not invent any rates, fees, exceptions, room names, or operational hours.
    7. Avoid sharing sensitive operational details or data security practices that are not directly asked.


    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
