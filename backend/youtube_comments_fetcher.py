import re
import os
import pandas as pd
from googleapiclient.discovery import build
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")

# -------------------------------
# Extract video ID from *any* YouTube URL
# -------------------------------
def extract_video_id(url_or_id: str):
    """
    Handles multiple URL formats:
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtube.com/shorts/VIDEO_ID
    - Direct VIDEO_ID input
    """
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"shorts/([A-Za-z0-9_-]{11})"
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    # fallback if it's already just an ID
    if len(url_or_id.strip()) == 11:
        return url_or_id.strip()
    raise ValueError(f"❌ Could not extract video ID from: {url_or_id}")

# -------------------------------
# Fetch comments using YouTube API
# -------------------------------
def get_video_comments(video_id_or_url, max_results=100):
    video_id = extract_video_id(video_id_or_url)
    youtube = build('youtube', 'v3', developerKey=API_KEY)

    comments, next_page_token = [], None
    while True:
        response = youtube.commentThreads().list(
            part='snippet',
            videoId=video_id,
            maxResults=max_results,
            pageToken=next_page_token,
            textFormat='plainText'
        ).execute()

        for item in response.get('items', []):
            comment = item['snippet']['topLevelComment']['snippet']
            comments.append({
                'author': comment.get('authorDisplayName'),
                'text': comment.get('textDisplay'),
                'likes': comment.get('likeCount'),
                'publishedAt': comment.get('publishedAt')
            })

        next_page_token = response.get('nextPageToken')
        if not next_page_token:
            break

    df = pd.DataFrame(comments)
    return df
