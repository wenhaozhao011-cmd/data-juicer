import json
import os

from loguru import logger

from .cache_utils import DATA_JUICER_ASSETS_CACHE

# Default directory to store auxiliary resources
ASSET_DIR = DATA_JUICER_ASSETS_CACHE

# Directory containing bundled asset files shipped with the package
BUNDLED_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")

# Default cached assets links for downloading (kept as last-resort fallback)
ASSET_LINKS = {
    "flagged_words": "https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/" "data_juicer/flagged_words.json",
    "stopwords": "https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/" "data_juicer/stopwords.json",
}


def _load_words_from_dir(words_dir, words_type):
    """Try to load words from JSON files in a directory."""
    words_dict = {}
    if not os.path.isdir(words_dir):
        return words_dict
    for filename in os.listdir(words_dir):
        if filename.endswith(".json") and words_type in filename:
            with open(os.path.join(words_dir, filename), "r") as file:
                loaded_words = json.load(file)
                for key in loaded_words:
                    if key in words_dict:
                        words_dict[key] += loaded_words[key]
                    else:
                        words_dict[key] = loaded_words[key]
    return words_dict


def load_words_asset(words_dir: str, words_type: str):
    """
    Load words from a asset file named `words_type`.

    Lookup order:
      1. User-specified ``words_dir`` (runtime cache).
      2. Bundled assets shipped with the package
         (``data_juicer/assets/``).
      3. Remote download from ASSET_LINKS (last resort).

    :param words_dir: directory that stores asset file(s)
    :param words_type: name of target words assets
    :return: a dict that stores words assets, whose keys are language
        names, and the values are lists of words
    """
    os.makedirs(words_dir, exist_ok=True)

    # 1. Try user-specified cache directory
    words_dict = _load_words_from_dir(words_dir, words_type)
    if words_dict:
        return words_dict

    # 2. Try bundled assets shipped with the package
    words_dict = _load_words_from_dir(BUNDLED_ASSETS_DIR, words_type)
    if words_dict:
        logger.info(
            f"Loaded {words_type} from bundled assets at {BUNDLED_ASSETS_DIR}"
        )
        # Cache a copy to the user directory for future fast access
        cache_path = os.path.join(words_dir, f"{words_type}.json")
        with open(cache_path, "w") as file:
            json.dump(words_dict, file)
        return words_dict

    # 3. Last resort: download from remote
    logger.info(
        f"Specified {words_dir} does not contain "
        f"any {words_type} files in json format, and bundled "
        "assets not found. Downloading from remote..."
    )
    if words_type not in ASSET_LINKS:
        raise ValueError(f"{words_type} is not available locally or in remote server.")
    import requests

    response = requests.get(ASSET_LINKS[words_type])
    words_dict = response.json()
    # cache the asset file locally
    cache_path = os.path.join(words_dir, f"{words_type}.json")
    with open(cache_path, "w") as file:
        json.dump(words_dict, file)

    return words_dict
