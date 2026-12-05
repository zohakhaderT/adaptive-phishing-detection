import pandas as pd
from urllib.parse import urlsplit, urlunsplit

train = pd.read_csv("data/external/legit_urls.csv")
test = pd.read_csv("data/external/test_urls.csv")

def normalize(url):
    try:
        p = urlsplit(str(url).strip())
        host = (p.hostname or "").lower().removeprefix("www.")
        path = p.path.rstrip("/") or "/"
        return urlunsplit(("https", host, path, p.query, ""))
    except Exception:
        return ""

def hostname(url):
    try:
        return (urlsplit(str(url).strip()).hostname or "").lower().removeprefix("www.")
    except Exception:
        return ""

train_urls = set(train["url"].map(normalize))
train_hosts = set(train["url"].map(hostname))

test["normalized"] = test["url"].map(normalize)
test["hostname"] = test["url"].map(hostname)

test["exact_overlap"] = test["normalized"].isin(train_urls)
test["hostname_overlap"] = test["hostname"].isin(train_hosts)

print("\nEXACT URL OVERLAP BY LABEL")
print(test.groupby(["label", "exact_overlap"]).size().to_string())

print("\nHOSTNAME OVERLAP BY LABEL")
print(test.groupby(["label", "hostname_overlap"]).size().to_string())

print("\nDUPLICATE NORMALIZED URL COUNTS")
print("Training:", train["url"].map(normalize).duplicated().sum())
print("Test:", test["normalized"].duplicated().sum())

print("\nLABEL DISTRIBUTION OF EXACT OVERLAPS")
print(test[test["exact_overlap"]]["label"].value_counts().to_string())
