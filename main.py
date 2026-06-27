import json
import os
import re

import numpy as np
from ollama import ChatResponse, Client
from sentence_transformers import CrossEncoder, SentenceTransformer, util

from config import MODEL_NAME, OLLAMA_HOST, OLLAMA_OPTIONS, RSS_FILTER_CONFIG, USER_TEXT
from generate_topics import main as generate_topics_main
from rss_processor import fetch_data_from_opml, generate_rss_feed

if not os.path.exists("interests.json") or os.path.getsize("interests.json") == 0:
    print("interests.json not found or empty. Generating topics...")
    generate_topics_main()

with open("interests.json", "r") as file:
    interests = json.load(file)

    positive_interests = interests["positive_topics"]
    negative_interests = interests["negative_topics"]
    hypothesis = interests["hypothesis"]


model = SentenceTransformer(RSS_FILTER_CONFIG["embedding_model"])

positive_interest_vectors = model.encode(positive_interests)
negative_interest_vectors = model.encode(negative_interests)

data = fetch_data_from_opml()
print(f"Total articles fetched: {len(data)}")
summaries = [article.summary for article in data if article.summary is not None]
total_articles = len(summaries)
summary_scores = [0.0] * total_articles

headline_vectors = model.encode(summaries)

SEMANTIC_SEARCH_TOP_N = RSS_FILTER_CONFIG["semantic_search_top_n"]
NEGATIVE_INTEREST_WEIGHT = RSS_FILTER_CONFIG["negative_interest_weight"]

results = util.semantic_search(
    positive_interest_vectors,
    headline_vectors,  # top_k=MAX_TITLES_PER_TOPIC
)
for i, interest in enumerate(positive_interests):
    for hit in results[i]:
        summary_scores[hit["corpus_id"]] += hit["score"]

results = util.semantic_search(
    negative_interest_vectors,
    headline_vectors,  # top_k=MAX_TITLES_PER_TOPIC
)
for i, interest in enumerate(negative_interests):
    for hit in results[i]:
        summary_scores[hit["corpus_id"]] -= NEGATIVE_INTEREST_WEIGHT * hit["score"]

filtered_articles = []
sorted_indices = np.argsort(summary_scores)[::-1]
for i in range(len(sorted_indices)):
    if i < SEMANTIC_SEARCH_TOP_N:
        filtered_articles.append(data[sorted_indices[i]])
    else:
        break
# print(f"Filtered articles: {[article.title for article in filtered_articles]}")

filtered_headlines = [article.title for article in filtered_articles]
filtered_headlines = list(set(filtered_headlines))  # Remove duplicates
print(f"Filtered headlines: {filtered_headlines}")

print(f"\nTotal unique headlines after filtering: {len(filtered_headlines)}")
filtered_triplets = [
    (i, article.title, article.summary) for i, article in enumerate(filtered_articles)
]
# print(*filtered_triplets,sep="\n")
with open("filtered_articles.json", "w") as file:
    json.dump(filtered_triplets, file, indent=4)


""" cross encoder path
pairs = [[hypothesis, article.summary] for article in filtered_articles]

model = CrossEncoder("cross-encoder/nli-deberta-v3-small")

# Model returns [contradiction, neutral, entailment] scores
scores = model.predict(pairs)
relevance = scores[:, 2]  # entailment column
negative_signal = scores[:, 0]  # contradiction column
PENALTY_2 = 0.5
final_scores = relevance - PENALTY_2 * negative_signal

sorted_indices = np.argsort(final_scores)[::-1][:TOP_N]
final_articles = filtered_articles[sorted_indices] """
client = Client(
    host=OLLAMA_HOST,
    # headers={'Authorization': 'Bearer ' + os.environ.get('OLLAMA_API_KEY')}
)
# llm path
LLM_BATCH_SIZE = RSS_FILTER_CONFIG["llm_batch_size"]
PER_BATCH_LIMIT = RSS_FILTER_CONFIG["per_batch_limit"]
FINAL_ARTICLE_NUM = RSS_FILTER_CONFIG["final_article_num"]
batches = [
    filtered_articles[i : i + LLM_BATCH_SIZE]
    for i in range(0, len(filtered_articles), LLM_BATCH_SIZE)
]

# Process each batch individually
batch_results = []
for batch_idx, batch in enumerate(batches):
    print(f"Processing batch {batch_idx + 1}/{len(batches)}")

    # Create a mapping from batch indices to original indices
    batch_index_mapping = {}
    batch_articles = []
    for i, article in enumerate(batch):
        batch_index_mapping[i] = filtered_articles.index(article)
        batch_articles.append(article)

    PROMPT = (
        """You are a personal news curator for a specific reader.

READER'S INTERESTS:
"""
        + USER_TEXT
        + """

ARTICLES:
"""
        + "\n".join(
            [
                f"ID: {i}, Title: {article.title}, Summary: {article.summary}"
                for i, article in enumerate(batch_articles)
            ]
        )
        + f"""

Your task is to select the {PER_BATCH_LIMIT} most valuable articles for this reader by balancing two factors:
- Relevance: how closely the article matches the reader's stated interests
- Importance: how significant the event is in the context of the reader's interests
  (major releases, security issues, significant shifts score high;
  routine updates, minor patches, tangential mentions score low)

Rules:
- Return exactly {PER_BATCH_LIMIT} IDs, or fewer only if fewer than {PER_BATCH_LIMIT} articles are worth reading
- Order them from most to least valuable
- Prefer variety — do not return multiple articles covering the same event
- Ignore articles that are only loosely related to the reader's interests even if they seem important

Return only a JSON array of integer IDs. No explanation, no preamble, no markdown.
Example output: [3, 0, 7, 1, 4]"""
    )

    response: ChatResponse = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": PROMPT,
            },
        ],
        think=True,
        options=OLLAMA_OPTIONS,
    )

    try:
        # Parse the response to get selected IDs

        cleaned = re.sub(
            r"```(?:json)?\s*|\s*```", "", response.message.content
        ).strip()
        selected_ids = json.loads(cleaned)

        # Map batch IDs back to original filtered_articles indices
        original_ids = [
            batch_index_mapping[batch_id]
            for batch_id in selected_ids
            if batch_id in batch_index_mapping
        ]
        batch_results.extend(original_ids)
        print(f"Selected articles from batch {batch_idx + 1}: {original_ids}")
    except Exception as e:
        print(f"Error processing batch {batch_idx + 1}: {e}")
        continue

# Final LLM call to select top 10 from all batch results
print(f"Total articles selected from all batches: {len(batch_results)}")

if batch_results:
    # Get unique articles and limit to a reasonable number for final selection
    batch_results = list(set(batch_results))[:30]  # Limit to 30 for final selection

    final_articles = [filtered_articles[i] for i in batch_results]

    FINAL_PROMPT = (
        """You are a personal news curator for a specific reader.

READER'S INTERESTS:
"""
        + USER_TEXT
        + """

ARTICLES:
"""
        + "\n".join(
            [
                f"ID: {i}, Title: {article.title}, Summary: {article.summary}"
                for i, article in enumerate(final_articles)
            ]
        )
        + f"""

Your task is to select the {FINAL_ARTICLE_NUM} most valuable articles for this reader by balancing two factors:
- Relevance: how closely the article matches the reader's stated interests
- Importance: how significant the event is in the context of the reader's interests
  (major releases, security issues, significant shifts score high;
  routine updates, minor patches, tangential mentions score low)

Rules:
- Return exactly {FINAL_ARTICLE_NUM} IDs, or fewer only if fewer than {FINAL_ARTICLE_NUM} articles are worth reading
- Order them from most to least valuable
- Prefer variety — do not return multiple articles covering the same event
- Ignore articles that are only loosely related to the reader's interests even if they seem important

Return only a JSON array of integer IDs. No explanation, no preamble, no markdown.
Example output: [7, 2, 15, 3, 28, 11, 6, 19, 34, 1]"""
    )

    final_response: ChatResponse = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": FINAL_PROMPT,
            },
        ],
        think=True,
        options=OLLAMA_OPTIONS,
    )

    try:
        # Parse the final response

        cleaned = re.sub(
            r"```(?:json)?\s*|\s*```", "", final_response.message.content
        ).strip()
        final_selected_ids = json.loads(cleaned)

        # Map final IDs back to original filtered_articles indices
        original_final_ids = [
            batch_results[i] for i in final_selected_ids if i < len(batch_results)
        ]

        print("\nFinal selected article IDs:", original_final_ids)
        print("\nFinal selected articles:")
        for i, article_id in enumerate(original_final_ids):
            article = filtered_articles[article_id]
            print(f"{i + 1}. ID: {article_id}")
            print(f"   Title: {article.title}")
            print(f"   Summary: {article.summary}")
            print()
        generate_rss_feed(
            [filtered_articles[i] for i in original_final_ids], "feed.xml"
        )
    except Exception as e:
        print(f"Error in final selection: {e}")
        print("LLM response was:", final_response.message.content)
else:
    print("No articles selected from batches")
