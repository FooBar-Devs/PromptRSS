import os
import tomllib

CONFIG_FILE = "config.toml"
if not os.path.exists(CONFIG_FILE):
    raise FileNotFoundError(
        f"Configuration file '{CONFIG_FILE}' not found. Copy 'config.toml.example' to '{CONFIG_FILE}' and edit it with your settings."
    )
with open(CONFIG_FILE, "rb") as f:
    _cfg = tomllib.load(f)

USER_TEXT = _cfg["user_prompt"]
OLLAMA_HOST = _cfg["ollama_host"]
OLLAMA_OPTIONS = _cfg["ollama_options"]
MODEL_NAME = _cfg["model_name"]

RSS_FEED_CONFIG = _cfg["rss_feed"]
RSS_FILTER_CONFIG = _cfg["rss_filter"]