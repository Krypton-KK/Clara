# # embeddings.py
# from langchain_community.embeddings import LlamaCppEmbeddings
#
# def get_local_embeddings():
#     return LlamaCppEmbeddings(
#         model_path="/Users/krypton/Clara/.model/embeddinggemma-300m-Q4_0.gguf",
#         n_ctx=2048,
#         n_batch=512,
#         n_gpu_layers=35,   # adjust based on your GPU
#         verbose=False
#     )


# embeddings.py
from langchain_community.embeddings import LlamaCppEmbeddings
from llama_cpp import Llama
import os

def embedding_model():
    llm = Llama.from_pretrained(
        repo_id="unsloth/embeddinggemma-300m-GGUF",
        filename="embeddinggemma-300m-Q4_0.gguf",
        verbose=False
    )
    return llm

def get_local_embeddings():
    return embedding_model()