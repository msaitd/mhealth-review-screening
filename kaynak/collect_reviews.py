import argparse
import csv
import hashlib
import json
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_id(*parts: str) -> str:
    value = "|".join(part or "" for part in parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def read_apps(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def collect_google_play(app: dict, limit: int) -> list[dict]:
    from google_play_scraper import Sort, reviews

    package = app.get("play_package", "").strip()
    if not package:
        return []

    rows = []
    token = None
    seen_tokens = set()
    collected_at = utc_now_iso()
    unlimited = limit <= 0

    while unlimited or len(rows) < limit:
        count = 200 if unlimited else min(200, limit - len(rows))
        batch, token = reviews(
            package,
            lang=app.get("language", "tr") or "tr",
            country=app.get("country", "tr") or "tr",
            sort=Sort.NEWEST,
            count=count,
            continuation_token=token,
        )
        if not batch:
            break

        for item in batch:
            text = item.get("content") or ""
            review_id = item.get("reviewId") or stable_id(app["app_key"], "google_play", text, str(item.get("at")))
            rows.append(
                {
                    "app_key": app["app_key"],
                    "app_name": app["app_name"],
                    "store": "google_play",
                    "store_app_id": package,
                    "review_id": review_id,
                    "review_date": item.get("at").isoformat() if item.get("at") else "",
                    "rating": item.get("score"),
                    "title": "",
                    "text": text,
                    "thumbs_up": item.get("thumbsUpCount"),
                    "app_version": item.get("reviewCreatedVersion") or "",
                    "collected_at": collected_at,
                }
            )

        if token is None:
            break
        token_key = repr(token)
        if token_key in seen_tokens:
            break
        seen_tokens.add(token_key)

    return rows


def collect_app_store(app: dict, limit: int) -> list[dict]:
    app_id = app.get("app_store_id", "").strip()
    if not app_id:
        return []

    country = (app.get("country", "tr") or "tr").lower()
    collected_at = utc_now_iso()
    rows = []
    unlimited = limit <= 0

    # Apple exposes recent public app reviews through country-specific iTunes RSS feeds.
    # The feed is paginated, and entries without an im:rating field are skipped.
    page = 1
    while True:
        if not unlimited and len(rows) >= limit:
            break
        url = (
            f"https://itunes.apple.com/{quote(country)}/rss/customerreviews/"
            f"page={page}/id={quote(app_id)}/sortby=mostrecent/json"
        )
        request = Request(url, headers={"User-Agent": "health-app-review-study/0.1"})
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError):
            break

        entries = payload.get("feed", {}).get("entry", [])
        if isinstance(entries, dict):
            entries = [entries]
        review_entries = [entry for entry in entries if "im:rating" in entry]
        if not review_entries:
            break

        for item in review_entries:
            text = item.get("content", {}).get("label", "")
            title = item.get("title", {}).get("label", "")
            review_id = item.get("id", {}).get("label") or stable_id(app["app_key"], "app_store", text, item.get("updated", {}).get("label", ""))
            rows.append(
                {
                    "app_key": app["app_key"],
                    "app_name": app["app_name"],
                    "store": "app_store",
                    "store_app_id": app_id,
                    "review_id": review_id,
                    "review_date": item.get("updated", {}).get("label", ""),
                    "rating": item.get("im:rating", {}).get("label", ""),
                    "title": title,
                    "text": text,
                    "thumbs_up": "",
                    "app_version": item.get("im:version", {}).get("label", ""),
                    "collected_at": collected_at,
                }
            )
            if not unlimited and len(rows) >= limit:
                break
        page += 1
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect public Google Play and App Store reviews for selected health apps.")
    parser.add_argument("--apps", type=Path, default=Path("config/apps_seed.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--limit", type=int, default=500, help="Reviews per app-store pair. Use 0 to fetch until public pagination is exhausted.")
    parser.add_argument("--stores", default="google_play,app_store", help="Comma-separated stores: google_play,app_store")
    args = parser.parse_args()

    stores = {item.strip() for item in args.stores.split(",") if item.strip()}
    apps = read_apps(args.apps)
    all_rows = []

    for app in tqdm(apps, desc="apps"):
        if "google_play" in stores:
            try:
                all_rows.extend(collect_google_play(app, args.limit))
            except Exception as exc:
                print(f"[warn] Google Play failed for {app['app_key']}: {exc}")

        if "app_store" in stores:
            try:
                all_rows.extend(collect_app_store(app, args.limit))
            except Exception as exc:
                print(f"[warn] App Store failed for {app['app_key']}: {exc}")

    date_tag = datetime.now().strftime("%Y%m%d")
    out_path = args.out / f"reviews_{date_tag}.jsonl"
    write_jsonl(out_path, all_rows)
    print(f"Wrote {len(all_rows)} reviews to {out_path}")


if __name__ == "__main__":
    main()
