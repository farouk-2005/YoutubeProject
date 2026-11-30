from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import numpy as np
import pandas as pd
import os

load_dotenv()

yt = build('youtube', 'v3', developerKey=os.getenv('developerKey'))

BASE = "https://www.googleapis.com/youtube/v3"

def get_channel_id(handle: str) -> str:
    try:
        res = yt.channels().list(part = "id", forHandle=handle).execute()
    except HttpError as e:
        print(f"skip {handle}: {e.reason}")
    return res["items"][0]["id"]

def top_video_ids(channel_id: str, n: int = 50) -> list[str]:
    try:
        res = yt.search().list(part="id", channelId=channel_id, type="video",
                                maxResults=n, order="viewCount").execute()
    except HttpError as e:
        print(f"skip")
    return [item["id"]["videoId"] for item in res["items"]]

def video_stats(ids):
    res = yt.videos().list(part="snippet,statistics", id=",".join(ids)).execute()
    for v in res["items"]:
        print(v["id"], v["statistics"]["viewCount"], v["snippet"]["title"])

def fetch_comments(video_id, max_pages=3):
    rows = []
    page_token = None

    for _ in range(max_pages):
        try:
            res = yt.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=100,          # API max per page
                order="relevance",       # surfaces popular comments first
                textFormat="plainText",
                pageToken=page_token,    # None on the first call is fine
            ).execute()
        except HttpError as e:           # e.g. commentsDisabled
            print(f"skip {video_id}: {e.reason}")
            if not rows:
                return -1
            break

        for it in res["items"]:
            top = it["snippet"]["topLevelComment"]
            rows.append({
                "comment_id": top["id"],
                "video_id": video_id,
                "text": top["snippet"]["textDisplay"],
                "likes": top["snippet"]["likeCount"],
                "reply_count": it["snippet"]["totalReplyCount"],
                "published_at": top["snippet"]["publishedAt"],
                "author_id": top["snippet"]['authorChannelId']["value"]
            })

        page_token = res.get("nextPageToken")
        if not page_token:               # no more pages
            break

    rows.sort(key=lambda r: r["likes"], reverse=True)
    return rows[:100]

def build_dataset(handles: list[str],
                  n_videos: int = 50,
                  max_pages: int = 3,
                  out_path: str = "comments.csv") -> pd.DataFrame:
    all_rows = []

    for handle in handles:
        channel_id = get_channel_id(handle)
        if channel_id is None:
            continue

        for video_id in top_video_ids(channel_id, n_videos):
            all_rows.extend(fetch_comments(video_id, max_pages))

        print(f"{handle}: {len(all_rows)} comments so far")

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("No comments collected.")
        return df

    df = df.drop_duplicates(subset="comment_id")

    out = df[["comment_id", "video_id", "text", "likes"]].rename(columns={"text": "comment"})
    # flatten newlines/extra spaces so each comment sits on one line (easier to label)
    out["comment"] = out["comment"].str.replace(r"\s+", " ", regex=True).str.strip()
    out = out[out["comment"] != ""]
    out["classe"] = np.nan               # to be labeled later

    # utf-8-sig so Excel displays Arabic / emojis correctly
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(out)} comments to {out_path}")
    return out


if __name__ == "__main__":
    HANDLES = ["@freecodecamp"]   # replace with your channels
    build_dataset(HANDLES, n_videos=50, max_pages=3, out_path="comments.csv")

