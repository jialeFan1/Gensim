import gensim.downloader as api
import os
from nltk.corpus import wordnet as wn
from hw2 import synsetSimValue, crossSynsetSimValue



os.environ["GENSIM_DATA_DIR"] = "/Users/fan/gensim-data"

# Load Word2Vec model
model = api.load("word2vec-google-news-300")

# Example synset
dog_synset = wn.synset('dog.n.01')
cat_synset = wn.synset('cat.n.01')

# Using synsetSimValue
print("Synset Similarity (Dog):", synsetSimValue(model, dog_synset))

# Using crossSynsetSimValue
print("Cross Synset Similarity (Dog, Cat):", crossSynsetSimValue(model, dog_synset, cat_synset))
