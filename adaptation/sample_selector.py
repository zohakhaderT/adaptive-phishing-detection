
def select_samples(samples, predict_proba=None, uncertainty_threshold=0.15):
    """
    Select unique, informative URL samples for adaptation.
    Does not assign or verify labels.
    """
    unique_samples = []
    seen_urls = set()

    for sample in samples:
        url = sample.get("url")

        if not isinstance(url, str) or not url.strip():
            continue

        url = url.strip()

        if url in seen_urls:
            continue

        seen_urls.add(url)
        unique_samples.append(sample)

    if predict_proba is None or not unique_samples:
        return unique_samples

    urls = [sample["url"].strip() for sample in unique_samples]
    probabilities = predict_proba(urls)

    if len(probabilities) != len(unique_samples):
        raise ValueError("Prediction count does not match sample count.")

    selected = []

    for sample, probability in zip(unique_samples, probabilities):
        probability = float(probability)

        if not 0 <= probability <= 1:
            raise ValueError("Probabilities must be between 0 and 1.")

        if abs(probability - 0.5) <= uncertainty_threshold:
            selected.append(sample)

    return selected
