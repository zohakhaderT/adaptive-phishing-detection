
from urllib.parse import quote


def generate_obfuscated_samples(samples):
    """
    Generate controlled URL variants for robustness testing.

    Each output records the original URL and the transformation.
    Generated variants are NOT automatically considered valid
    phishing samples or assigned verified labels.
    """
    generated = []
    seen_urls = set()

    for sample in samples:
        original_url = sample.get("url")

        if not isinstance(original_url, str) or not original_url.strip():
            continue

        original_url = original_url.strip()

        # Transformation 1: encode selected URL characters.
        transformed_url = quote(original_url, safe=":/?&=#.%")

        if transformed_url != original_url and transformed_url not in seen_urls:
            generated.append({
                "url": transformed_url,
                "original_url": original_url,
                "transformation": "percent_encoding",
                "label": None,
                "label_verified": False,
            })
            seen_urls.add(transformed_url)

    return generated
