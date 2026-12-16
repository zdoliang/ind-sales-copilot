from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import uvicorn

app = FastAPI(title="Douyin Content Analysis API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class VideoAnalysisRequest(BaseModel):
    video_url: str
    analyze_comments: bool = True
    analyze_music: bool = True
    analyze_hashtags: bool = True

class VideoMetrics(BaseModel):
    views: int
    likes: int
    comments: int
    shares: int
    saves: int
    engagement_rate: float

class CommentAnalysis(BaseModel):
    total_comments: int
    sentiment_score: float
    top_keywords: List[str]
    question_ratio: float

class MusicAnalysis(BaseModel):
    track_id: str
    title: str
    artist: str
    usage_count: int
    trend_score: float

class HashtagAnalysis(BaseModel):
    tag: str
    volume: int
    growth_rate: float
    competition_score: float

class VideoAnalysisResponse(BaseModel):
    video_id: str
    metrics: VideoMetrics
    comments: Optional[CommentAnalysis] = None
    music: Optional[MusicAnalysis] = None
    hashtags: Optional[List[HashtagAnalysis]] = None
    recommendations: List[str]

@app.get("/")
async def root():
    return {"message": "Douyin Content Analysis API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/api/v1/analyze", response_model=VideoAnalysisResponse)
async def analyze_video(request: VideoAnalysisRequest):
    """
    Analyze a Douyin video URL and return comprehensive metrics
    """
    try:
        # Extract video ID from URL (placeholder logic)
        video_id = extract_video_id(request.video_url)

        # Mock data - replace with actual Douyin API integration
        metrics = VideoMetrics(
            views=125000,
            likes=8500,
            comments=1200,
            shares=3400,
            saves=2100,
            engagement_rate=12.8
        )

        comments = None
        if request.analyze_comments:
            comments = CommentAnalysis(
                total_comments=1200,
                sentiment_score=0.72,
                top_keywords=["好看", "想要同款", "怎么拍的", "音乐好听", "博主很棒"],
                question_ratio=0.35
            )

        music = None
        if request.analyze_music:
            music = MusicAnalysis(
                track_id="DYM_2024_001234",
                title="Summer Vibes",
                artist="DJ Xiao",
                usage_count=45000,
                trend_score=8.5
            )

        hashtags = None
        if request.analyze_hashtags:
            hashtags = [
                HashtagAnalysis(tag="#夏日穿搭", volume=2500000, growth_rate=15.3, competition_score=7.2),
                HashtagAnalysis(tag="#OOTD", volume=8900000, growth_rate=8.7, competition_score=8.9),
                HashtagAnalysis(tag="#平价好物", volume=1200000, growth_rate=22.1, competition_score=6.5),
            ]

        recommendations = generate_recommendations(metrics, comments, music, hashtags)

        return VideoAnalysisResponse(
            video_id=video_id,
            metrics=metrics,
            comments=comments,
            music=music,
            hashtags=hashtags,
            recommendations=recommendations
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def extract_video_id(url: str) -> str:
    """Extract video ID from Douyin URL"""
    import re
    patterns = [
        r'video/(\d+)',
        r'modal_id=(\d+)',
        r'item_ids=(\d+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return "unknown"

def generate_recommendations(metrics: VideoMetrics, comments: CommentAnalysis, music: MusicAnalysis, hashtags: List[HashtagAnalysis]) -> List[str]:
    """Generate content optimization recommendations"""
    recs = []

    if metrics.engagement_rate < 10:
        recs.append("提高互动率：在视频前3秒设置悬念，增加评论区引导话术")

    if comments and comments.question_ratio > 0.3:
        recs.append("评论区提问率高，建议制作Q&A跟进视频或置顶回复常见问题")

    if music and music.trend_score > 8:
        recs.append(f"背景音乐《{music.title}》正在上升期，建议趁热度制作系列内容")

    if hashtags:
        trending_tags = [h for h in hashtags if h.growth_rate > 15]
        if trending_tags:
            recs.append(f"发现高增长标签：{', '.join([h.tag for h in trending_tags])}，建议后续内容布局")

    if metrics.saves / max(metrics.views, 1) > 0.015:
        recs.append("收藏率较高，内容实用性强，可考虑制作『干货合集』或『保存备用』系列")

    return recs

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)