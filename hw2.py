from nltk.corpus import wordnet as wn
import numpy as np
from itertools import combinations
import gensim.downloader as api
from transformers import BertTokenizer, BertModel
import torch
from scipy.spatial.distance import cosine

def genBERTVector(model, tokenizer, word, sentences):
    vectors = []
    for sentence in sentences:
        # Tokenize the sentence and add special tokens
        inputs = tokenizer(sentence, return_tensors="pt")

        # Find the index of the word in the tokenized sentence
        word_tokens = tokenizer.tokenize(word)
        first_word_token = word_tokens[0]
        try:
            word_index = inputs["input_ids"][0].tolist().index(tokenizer.convert_tokens_to_ids(first_word_token))
        except ValueError:
            # Word not found in this sentence
            vectors.append([])
            continue

        # Get the embeddings for the sentence
        with torch.no_grad():
            outputs = model(**inputs)

        # Extract the embeddings for the word's index, handling cases where the word is split into subwords
        if word_index:
            # Get the embeddings for the first subword token of the word
            word_embedding = outputs.last_hidden_state[0, word_index, :]
            vectors.append(word_embedding.tolist())
        else:
            vectors.append([])

    return vectors

def calculate_similarity(vectors):
    similarities = []
    for i in range(len(vectors)):
        for j in range(i+1, len(vectors)):
            if vectors[i] != [] and vectors[j] != []:
                similarity = 1 - cosine(vectors[i], vectors[j])
                similarities.append(similarity)

    if similarities:
        return {
            "average": np.mean(similarities),
            "standard_deviation": np.std(similarities),
            "minimum": np.min(similarities),
            "maximum": np.max(similarities)
        }
    else:
        return {
            "average": 0,
            "standard_deviation": 0,
            "minimum": 0,
            "maximum": 0
        }


def synsetSimValue(model, sset):
    words = list(sset.lemma_names())
    if len(words) <= 1:
        return []

    similarities = []
    for i in range(len(words) - 1):
        for j in range(i + 1, len(words)):
            try:
                sim = model.similarity(words[i], words[j])
                similarities.append(sim)
            except KeyError:
                # If one of the words is not in the Word2Vec vocabulary.
                continue

    if len(similarities) == 0:
        return []

    if len(words) == 2:
        return similarities  # A list with one element.

    avg = np.mean(similarities)
    sd = np.std(similarities)
    min_sim = np.min(similarities)
    max_sim = np.max(similarities)
    return [avg, sd, min_sim, max_sim]


def crossSynsetSimValue(model, sset1, sset2):
    words1 = list(sset1.lemma_names())
    words2 = list(sset2.lemma_names())

    if len(words1) == 1 and len(words2) == 1:
        try:
            return [model.similarity(words1[0], words2[0])]
        except KeyError:
            return []

    similarities = []
    for word1 in words1:
        for word2 in words2:
            try:
                sim = model.similarity(word1, word2)
                similarities.append(sim)
            except KeyError:
                continue

    if len(similarities) == 0:
        return []

    avg = np.mean(similarities)
    sd = np.std(similarities)
    min_sim = np.min(similarities)
    max_sim = np.max(similarities)
    return [avg, sd, min_sim, max_sim]


def find_synsets_at_level(level, min_words=3, num_synsets=8):
    synsets = list(wn.all_synsets(pos=wn.NOUN))
    selected_synsets = []

    for synset in synsets:
        hypernyms = synset.hypernym_paths()
        for path in hypernyms:
            if len(path) == level + 1 and len(synset.lemma_names()) >= min_words:
                selected_synsets.append(synset)
                break
        if len(selected_synsets) >= num_synsets:
            break

    return selected_synsets


def form_pairs(synsets):
    pairs = list(combinations(synsets, 2))
    # Ensure each synset participates in exactly two pairs
    unique_pairs = []
    for i, synset in enumerate(synsets):
        if len(unique_pairs) < 8:
            first_pair = pairs[i]
            second_pair = pairs[-(i + 1)]
            if first_pair not in unique_pairs and second_pair not in unique_pairs:
                unique_pairs.append(first_pair)
                unique_pairs.append(second_pair)
    return unique_pairs


def main():
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)

    # Select synsets (example)
    selected_synsets = [
        wn.synset('layer.n.01'),  # Example synset
        wn.synset('bed.n.06')    # Another example synset
    ]

    # Generating sentences manually or through an automated process
    synset_sentences = {
        'layer.n.01': [
            "A thick layer of snow blanketed the landscape.",
            "She meticulously applied a layer of paint to the canvas, watching colors blend."
            "The geologist pointed out each layer of sedimentary rock, noting its age."
            "In the dessert, a layer of custard topped the sponge cake, followed by fresh fruit."
            "Gardeners often use a layer of mulch to help retain moisture in the soil."
            "The archaeologist discovered artifacts in the oldest layer of the excavation site."
            "A dense layer of fog made the early morning feel mysterious and secluded."
            "The cake boasted a rich layer of chocolate ganache, delighting all the guests."
            "He added a layer of insulation to the attic to keep the house warmer in winter."
            "The forest floor was a thick layer of leaves and moss, soft underfoot."
            "For added warmth, she wore a layer of thermal underwear beneath her clothes."
            "The atmosphere's ozone layer plays a crucial role in protecting us from UV radiation."
            "A layer of dust had settled on the furniture, untouched for years."
            "The lasagna was composed of several layers, each with its own distinct flavor."
            "A thin layer of ice formed on the pond overnight, glistening in the morning sun."
        ],
        'bed.n.06': [
            "The farmer plowed the field to prepare the seed bed.",
            "Fossil hunters searched the sedimentary bed for signs of ancient life."
            "The earthquake exposed a new bed of shale beneath the surface."
            "In the canyon, you can see a bed of limestone that dates back millions of years."
            "The mining company drilled into a bed rich in copper ore."
            "Layers of volcanic ash formed a unique bed in the geological record."
            "The bed of coal was discovered just beneath a layer of sandstone."
            "A bed of quartz was unearthed during the construction of the new tunnel."
            "The paleontologist identified a bed of fossils that could provide clues to the past ecosystem."
            "A bed of salt lies beneath the desert, remnants of an ancient sea."
            "The bed of the river shifted over centuries, carving new paths through the rock."
            "Drilling into the bedrock, scientists found a bed of natural gas."
            "A bed of precious stones was found in the mountainous region, sparking a mining rush."
            "The bed of the ancient lake was visible now, a testament to climatic changes over millennia."
            "In the geological survey, a new bed of rare earth minerals was mapped."
        ]
    }

    results = []
    for synset_id, sentences in synset_sentences.items():
        synset = wn.synset(synset_id)
        for lemma in synset.lemmas():
            word = lemma.name()
            vectors = genBERTVector(model, tokenizer, word, sentences)
            similarities = calculate_similarity(vectors)
            results.append({
                "synset_level": synset.min_depth(),
                "synset_id": synset_id,
                "word": word,
                **similarities
            })

    for result in results:
        print(f"Synset Level: {result['synset_level']}, Synset ID: {result['synset_id']}, Word: {result['word']}, "
              f"Average Similarity: {result['average']}, Standard Deviation: {result['standard_deviation']}, "
              f"Minimum: {result['minimum']}, Maximum: {result['maximum']}")
    # *************************************************************************************************
    model = api.load("word2vec-google-news-300")
    levels = [4, 6, 8, 10]
    all_selected_synsets = []

    print(f"Result collection with crossSynsetSimValue(model, sset1, sset2):")
    for level in levels:
        synsets = find_synsets_at_level(level)
        pairs = form_pairs(synsets)

        for sset1, sset2 in pairs:
            similarity_values = crossSynsetSimValue(model, sset1, sset2)
            if similarity_values:
                avg, sd, min_sim, max_sim = similarity_values
                print(f"Synset Level: {level}")
                print(f"Synset Pair: {sset1.name()}, {sset2.name()}")
                print(f"Average Similarity: {avg}")
                print(f"Standard Deviation: {sd}")
                print(f"Minimum: {min_sim}")
                print(f"Maximum: {max_sim}\n")
    # ********************************************************************************************************

    print(f"Result collection with synsetSimValue(model, sset):")

    for level in levels:
        synsets = find_synsets_at_level(level)
        all_selected_synsets.extend(synsets)

    for synset in all_selected_synsets:
        similarity_values = synsetSimValue(model, synset)
        if similarity_values:
            avg, sd, min_sim, max_sim = similarity_values
            print(f"Synset level: {synset.min_depth()}")
            print(f"Synset ID: {synset.name()}")
            print(f"Words in that synset: {', '.join(synset.lemma_names())}")
            print(f"Average similarity: {avg}")
            print(f"Standard Deviation: {sd}")
            print(f"Minimum: {min_sim}")
            print(f"Maximum: {max_sim}\n")
        else:
            print(f"Synset {synset.name()} does not have enough data for comparison.\n")
    # ********************************************************************************************************


if __name__ == "__main__":
    main()
