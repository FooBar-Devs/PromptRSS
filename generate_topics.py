import json
import re

from ollama import ChatResponse, Client

from config import MODEL_NAME, OLLAMA_HOST, OLLAMA_OPTIONS, USER_TEXT


def parse_topics(llm_output: str):
    # strip markdown fences if the model ignores the instruction
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", llm_output).strip()
    return json.loads(cleaned)


TOPIC_GEN_PROMPT = (
    """You are a search assistant helping filter news articles for a user.

The user has described their interests below. Your task is to analyze this description and produce two outputs:

1. TOPICS: Extract specific positive and negative topics for semantic search.
2. HYPOTHESIS: Rewrite the user's interests as a clean, concise hypothesis statement for an NLI model.

---

USER INTEREST DESCRIPTION:
"""
    + USER_TEXT
    + """

---

INSTRUCTIONS:

For TOPICS:
- Extract 4-8 positive topics: specific subjects the user wants to see
- Extract 2-6 negative topics: subjects the user explicitly does not want, or that are implied distractions from their core interests
- Each topic should be a short noun phrase (2-5 words), specific enough to be meaningful as a search query
- Do not overlap positive and negative topics
- If the user has not expressed any negative interests, infer likely distractions based on the positive topics (e.g. someone interested in AI research probably does not want AI product launches or funding news)

For HYPOTHESIS:
- Write a single sentence or two at most
- It must read as a factual statement about an ideal article, not about the user (do not use "I" or "the user")
- Capture the positive interests and the qualitative preferences (depth, format, tone) if the user expressed any
- Do not include negative interests in the hypothesis — those are handled separately
- It will be used as the hypothesis in an NLI entailment model, so it must be a clean, self-contained declarative statement

---

Respond only with a JSON object. No preamble, no explanation, no markdown formatting. Use this exact structure:

{
  "positive_topics": ["topic 1", "topic 2", ...],
  "negative_topics": ["topic 1", "topic 2", ...],
  "hypothesis": "This article ..."
}"""
)


def main():
    client = Client(
        host=OLLAMA_HOST,
        # headers={'Authorization': 'Bearer ' + os.environ.get('OLLAMA_API_KEY')}
    )
    response: ChatResponse = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": TOPIC_GEN_PROMPT,
            },
        ],
        think=True,
        options=OLLAMA_OPTIONS,
    )
    interests = parse_topics(response.message.content)
    print("Generated interests:", interests)

    with open("interests.json", "w") as file:
        json.dump(interests, file, indent=4, sort_keys=True)


if __name__ == "__main__":
    main()
