"""Small cached, rate-limited client for the public OpenF1 API (https://openf1.org)."""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://api.openf1.org/v1"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
MIN_INTERVAL = 2.1  # seconds between network calls (free tier allows 30 requests/minute)
_last_call = [0.0]
LOCKED = [False]   # set when OpenF1 refused a request because a live session is running


def _cache_path(endpoint, query):
    safe = re.sub(r"[^A-Za-z0-9_.=-]+", "_", query)
    return os.path.join(CACHE, f"{endpoint}__{safe}.json")


def get(endpoint, query="", refresh=False):
    """Fetch /v1/<endpoint>?<query>. `query` is a raw query string (so `date>=...` filters work).

    Returns a list (empty when the API answers 404 'No results found')."""
    os.makedirs(CACHE, exist_ok=True)
    path = _cache_path(endpoint, query)
    if not refresh and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    url = f"{BASE}/{endpoint}" + (f"?{urllib.parse.quote(query, safe='=&<>:+.-_')}" if query else "")
    for attempt in range(8):
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "f1sim/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                data = []
                break
            if e.code == 401:
                # OpenF1 closes the free API to everyone while a live session runs: use the cached copy if there is one
                LOCKED[0] = True
                if os.path.exists(path):
                    with open(path) as f:
                        return json.load(f)
                return []
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError(f"OpenF1 request failed after retries: {url}")
    if not isinstance(data, list):
        data = []
    with open(path, "w") as f:
        json.dump(data, f)
    return data
