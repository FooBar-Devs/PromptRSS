import json
import re

from ollama import ChatResponse, chat


def parse_topics(llm_output: str):
    # strip markdown fences if the model ignores the instruction
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", llm_output).strip()
    return json.loads(cleaned)

USER_TEXT = """I am an IT student in my twenties at master's degree. I'll list my interests starting from the most major ones.
I'm interested in practical measures for data privacy and protection. I'm also interested in news regarding the online user surveillance by big tech and other companies exploiting and misleading their users. 
I'm also doing self hosting on my own homelab server with over a dozen Docker services.
From IT I'm mostly interested in discovering new free and open source software (FOSS) and news on Linux development, along with LLM news, AI, and machine learning.
I also started gaining interest in making DIY devices (using e.g. RPi, ESP32) at home and automatizing various things.
Astronomy and astrophysics are also of interest to me.
In the finance world I'm interested in cryptocurrency projects like Cardano or Monero (but not scams, shitcoins, memecoins - I'm interested in actual projects that stand by anonymity, privacy, security). I'm also interested in Bitcoin news, mostly about its price fluctuations. News about stock market fluctuations and wars (factors that influence economy) are also of interest to me.

"""
TOPIC_GEN_PROMPT = """You are a search assistant helping filter news articles for a user.

The user has described their interests below. Your task is to analyze this description and produce two outputs:

1. TOPICS: Extract specific positive and negative topics for semantic search.
2. HYPOTHESIS: Rewrite the user's interests as a clean, concise hypothesis statement for an NLI model.

---

USER INTEREST DESCRIPTION:
""" + USER_TEXT + """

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

def main():
    response: ChatResponse = chat(
        model="gemma4",
        messages=[
            {
                "role": "user",
                "content": TOPIC_GEN_PROMPT,
            },
        ],
        think=True,
        options={"temperature":1.0,"top_p":0.95,"top_k":64}
    )
    interests = parse_topics(response.message.content)
    print("Generated interests:", interests)

    with open("interests.json", "w") as file:
        json.dump(interests, file, indent=4, sort_keys=True)

if __name__ == "__main__":
    main()