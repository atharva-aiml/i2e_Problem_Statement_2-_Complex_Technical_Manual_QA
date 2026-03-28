import numpy as np
from config.settings import client

def embed_text_batch(texts, batch_size=200):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
        )

        batch_embeddings = [np.array(e.embedding) for e in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings