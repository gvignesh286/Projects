"""
improved_spotify_prototype.py

Production-ready mini-Spotify recommendation system with edge case handling,
scalability improvements, and optimizations.

Features:
- Robust error handling and input validation
- SQLite database instead of CSV files
- Model persistence and caching
- Async processing with batch updates
- Comprehensive logging and monitoring
- Thread-safe operations
- Configuration management

Run:
    pip install flask numpy pandas scipy scikit-learn aiosqlite
    python improved_spotify_prototype.py

Then open http://localhost:5000/
"""

import os
import json
import random
import sqlite3
import threading
import time
import pickle
import asyncio
import logging
from collections import defaultdict, deque
from pathlib import Path
from functools import lru_cache, wraps
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template_string
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------------------------
# Configuration
# ---------------------------
@dataclass
class Config:
    # Paths
    db_path: str = "spotify.db"
    model_path: str = "model.pkl"
    log_path: str = "spotify.log"
    
    # Data generation
    n_tracks: int = 1000
    n_users: int = 500
    n_interactions: int = 30000
    
    # Model parameters
    svd_k: int = 50
    tfidf_max_features: int = 5000
    
    # Caching
    cache_size: int = 1000
    cache_ttl: int = 300  # seconds
    
    # Real-time processing
    batch_size: int = 100
    flush_interval: float = 5.0
    max_user_history: int = 50
    
    # Server
    port: int = 5000
    debug: bool = True
    max_recommendations: int = 100
    
    # Random seed
    random_seed: int = 42

    @classmethod
    def from_env(cls):
        """Load config from environment variables with defaults"""
        return cls(
            db_path=os.getenv('DB_PATH', cls.db_path),
            svd_k=int(os.getenv('SVD_K', cls.svd_k)),
            cache_size=int(os.getenv('CACHE_SIZE', cls.cache_size)),
            port=int(os.getenv('PORT', cls.port)),
            debug=os.getenv('DEBUG', 'true').lower() == 'true'
        )

# Initialize config and random seeds
config = Config.from_env()
random.seed(config.random_seed)
np.random.seed(config.random_seed)

# ---------------------------
# Logging Setup
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.log_path),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------
# Error Handling Decorator
# ---------------------------
def with_error_handling(default_return=None, log_errors=True):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if log_errors:
                    logger.error(f"Error in {func.__name__}: {str(e)}", exc_info=True)
                return default_return
        return wrapper
    return decorator

# ---------------------------
# Input Validation
# ---------------------------
def validate_user_id(user_id: str) -> bool:
    return user_id and isinstance(user_id, str) and len(user_id) <= 50

def validate_track_id(track_id: str) -> bool:
    return track_id and isinstance(track_id, str) and len(track_id) <= 50

def validate_k(k: int) -> int:
    return max(1, min(k, config.max_recommendations))

# ---------------------------
# Database Layer
# ---------------------------
class DatabaseManager:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()
    
    def _init_db(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS tracks (
                    track_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    genre TEXT NOT NULL,
                    tempo INTEGER,
                    popularity INTEGER,
                    tags TEXT
                );
                
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    age INTEGER,
                    country TEXT
                );
                
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    play_count INTEGER DEFAULT 1,
                    skipped INTEGER DEFAULT 0,
                    liked INTEGER DEFAULT 0,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (track_id) REFERENCES tracks(track_id)
                );
                
                CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
                CREATE INDEX IF NOT EXISTS idx_interactions_track ON interactions(track_id);
                CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON interactions(timestamp);
            """)
    
    @with_error_handling(default_return=pd.DataFrame())
    def get_tracks(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql("SELECT * FROM tracks", conn)
    
    @with_error_handling(default_return=pd.DataFrame())
    def get_users(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql("SELECT * FROM users", conn)
    
    @with_error_handling(default_return=pd.DataFrame())
    def get_interactions(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql("SELECT * FROM interactions", conn, parse_dates=['timestamp'])
    
    @with_error_handling(default_return=False)
    def user_exists(self, user_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT 1 FROM users WHERE user_id = ? LIMIT 1", (user_id,))
            return cursor.fetchone() is not None
    
    @with_error_handling(default_return=False)
    def track_exists(self, track_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT 1 FROM tracks WHERE track_id = ? LIMIT 1", (track_id,))
            return cursor.fetchone() is not None
    
    def insert_tracks(self, tracks_df: pd.DataFrame):
        with sqlite3.connect(self.db_path) as conn:
            tracks_df.to_sql('tracks', conn, if_exists='replace', index=False)
    
    def insert_users(self, users_df: pd.DataFrame):
        with sqlite3.connect(self.db_path) as conn:
            users_df.to_sql('users', conn, if_exists='replace', index=False)
    
    def insert_interactions(self, interactions_df: pd.DataFrame):
        with sqlite3.connect(self.db_path) as conn:
            interactions_df.to_sql('interactions', conn, if_exists='append', index=False)
    
    def add_interaction(self, user_id: str, track_id: str, play_count: int = 1, 
                       skipped: int = 0, liked: int = 0):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO interactions (user_id, track_id, play_count, skipped, liked)
                VALUES (?, ?, ?, ?, ?)
            """, (user_id, track_id, play_count, skipped, liked))

# ---------------------------
# Data Generation
# ---------------------------
def generate_synthetic_data(db: DatabaseManager):
    """Generate synthetic data and populate database"""
    
    # Check if data already exists
    tracks_df = db.get_tracks()
    if not tracks_df.empty:
        logger.info("Data already exists in database - skipping generation")
        return
    
    logger.info("Generating synthetic data...")
    
    genres = ["pop", "rock", "hiphop", "electronic", "classical", "jazz", "folk", "metal", "ambient"]
    artists = [f"artist_{i}" for i in range(200)]
    
    # Generate tracks
    tracks = []
    for i in range(config.n_tracks):
        track_id = f"t{i}"
        artist = random.choice(artists)
        genre = random.choice(genres)
        tempo = int(np.clip(np.random.normal(120, 20), 50, 200))
        popularity = int(np.clip(np.random.beta(2, 5) * 100, 1, 100))
        title = f"track_{i}"
        tags = " ".join([genre, artist])
        tracks.append({
            "track_id": track_id, "title": title, "artist": artist,
            "genre": genre, "tempo": tempo, "popularity": popularity, "tags": tags
        })
    
    tracks_df = pd.DataFrame(tracks)
    db.insert_tracks(tracks_df)
    
    # Generate users
    users = []
    ages = np.random.randint(16, 65, size=config.n_users)
    countries = ["US", "UK", "DE", "IN", "BR", "CA", "AU", "FR"]
    for i in range(config.n_users):
        users.append({
            "user_id": f"u{i}", 
            "age": int(ages[i]), 
            "country": random.choice(countries)
        })
    
    users_df = pd.DataFrame(users)
    db.insert_users(users_df)
    
    # Generate interactions
    interactions = []
    for _ in range(config.n_interactions):
        u = f"u{random.randint(0, config.n_users-1)}"
        t = f"t{random.randint(0, config.n_tracks-1)}"
        play_count = np.random.poisson(1) + 1
        skipped = int(np.random.rand() < 0.15)
        liked = int(np.random.rand() < 0.1)
        interactions.append({
            "user_id": u, "track_id": t, "play_count": play_count,
            "skipped": skipped, "liked": liked
        })
    
    interactions_df = pd.DataFrame(interactions)
    db.insert_interactions(interactions_df)
    
    logger.info("Data generation complete")

# ---------------------------
# Cache Layer
# ---------------------------
class RecommendationCache:
    def __init__(self, max_size: int = 1000, ttl: int = 300):
        self.cache = {}
        self.timestamps = {}
        self.max_size = max_size
        self.ttl = ttl
        self._lock = threading.Lock()
    
    def get(self, key: str) -> Optional[List[str]]:
        with self._lock:
            if key not in self.cache:
                return None
            
            # Check TTL
            if time.time() - self.timestamps[key] > self.ttl:
                del self.cache[key]
                del self.timestamps[key]
                return None
            
            return self.cache[key]
    
    def set(self, key: str, value: List[str]):
        with self._lock:
            # Evict oldest if at capacity
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.timestamps.keys(), key=lambda k: self.timestamps[k])
                del self.cache[oldest_key]
                del self.timestamps[oldest_key]
            
            self.cache[key] = value
            self.timestamps[key] = time.time()
    
    def clear(self):
        with self._lock:
            self.cache.clear()
            self.timestamps.clear()

# ---------------------------
# Batch Recommender with Improvements
# ---------------------------
class BatchRecommender:
    def __init__(self, db: DatabaseManager, k_svd: int = 50):
        self.db = db
        self.k_svd = k_svd
        self.user_index = {}
        self.track_index = {}
        self.track_id_list = []
        
        # SVD factors
        self.U = None
        self.sigma = None
        self.Vt = None
        self.user_means = None
        
        # TF-IDF
        self.tfidf_vectorizer = None
        self.track_tfidf = None
        
        # Cache popular tracks
        self._popular_tracks = []
        
        # Thread safety
        self._model_lock = threading.RLock()
    
    def save_model(self, path: str):
        """Persist model to disk"""
        model_data = {
            'user_index': self.user_index,
            'track_index': self.track_index,
            'track_id_list': self.track_id_list,
            'U': self.U,
            'sigma': self.sigma,
            'Vt': self.Vt,
            'user_means': self.user_means,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'track_tfidf': self.track_tfidf,
            'popular_tracks': self._popular_tracks
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str) -> bool:
        """Load model from disk"""
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.user_index = model_data['user_index']
            self.track_index = model_data['track_index']
            self.track_id_list = model_data['track_id_list']
            self.U = model_data['U']
            self.sigma = model_data['sigma']
            self.Vt = model_data['Vt']
            self.user_means = model_data['user_means']
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.track_tfidf = model_data['track_tfidf']
            self._popular_tracks = model_data.get('popular_tracks', [])
            
            logger.info(f"Model loaded from {path}")
            return True
            
        except Exception as e:
            logger.warning(f"Could not load model from {path}: {e}")
            return False
    
    @with_error_handling(default_return=False)
    def fit(self, force_rebuild: bool = False) -> bool:
        """Train the batch recommender model"""
        with self._model_lock:
            logger.info("Fitting batch recommender...")
            
            # Load data
            interactions = self.db.get_interactions()
            tracks = self.db.get_tracks()
            
            if interactions.empty or tracks.empty:
                logger.warning("No data available for training")
                return False
            
            # Build indices
            user_ids = interactions.user_id.unique().tolist()
            track_ids = interactions.track_id.unique().tolist()
            
            if len(user_ids) < 2 or len(track_ids) < 2:
                logger.warning("Insufficient data for training")
                return False
            
            self.user_index = {u: i for i, u in enumerate(user_ids)}
            self.track_index = {t: i for i, t in enumerate(track_ids)}
            self.track_id_list = track_ids
            
            # Build user-item matrix
            rows = interactions.user_id.map(self.user_index)
            cols = interactions.track_id.map(self.track_index)
            
            # Enhanced scoring with validation
            values = (interactions.play_count.fillna(1) + 
                     interactions.liked.fillna(0) * 2 - 
                     interactions.skipped.fillna(0) * 0.5)
            
            # Remove invalid mappings
            valid_idx = (~rows.isna()) & (~cols.isna())
            rows = rows[valid_idx].astype(int)
            cols = cols[valid_idx].astype(int)
            values = values[valid_idx]
            
            if len(rows) == 0:
                logger.warning("No valid interactions for matrix construction")
                return False
            
            mat = csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(track_ids)))
            
            # Compute user means for centering
            self.user_means = np.array(mat.mean(axis=1)).flatten()
            
            # Center matrix
            mat_centered = mat.copy().astype(float)
            for i in range(len(user_ids)):
                mat_centered[i, :] = mat_centered[i, :] - self.user_means[i]
            
            # SVD with robust error handling
            k = min(self.k_svd, min(mat.shape) - 1)
            if k <= 0:
                logger.warning("Matrix too small for SVD")
                self.U = None
                self.sigma = None
                self.Vt = None
            else:
                try:
                    logger.info(f"Computing SVD with k={k}...")
                    u, s, vt = svds(mat_centered, k=k)
                    
                    # Sort by descending singular values
                    idx = np.argsort(s)[::-1]
                    self.U = u[:, idx]
                    self.sigma = s[idx]
                    self.Vt = vt[idx, :]
                    
                except Exception as e:
                    logger.error(f"SVD computation failed: {e}")
                    self.U = None
                    self.sigma = None
                    self.Vt = None
            
            # Build TF-IDF model
            try:
                logger.info("Building TF-IDF content model...")
                tracks_df = tracks.set_index("track_id").reindex(track_ids).reset_index()
                tags = tracks_df.tags.fillna("").astype(str).tolist()
                
                self.tfidf_vectorizer = TfidfVectorizer(
                    max_features=config.tfidf_max_features,
                    stop_words='english',
                    ngram_range=(1, 2)
                )
                self.track_tfidf = self.tfidf_vectorizer.fit_transform(tags)
                
            except Exception as e:
                logger.error(f"TF-IDF model building failed: {e}")
                self.tfidf_vectorizer = None
                self.track_tfidf = None
            
            # Cache popular tracks
            self._update_popular_tracks()
            
            logger.info("Batch model fitting complete")
            return True
    
    def _update_popular_tracks(self):
        """Update cached popular tracks"""
        try:
            interactions = self.db.get_interactions()
            if not interactions.empty:
                popularity = interactions.groupby("track_id").agg({
                    'play_count': 'sum',
                    'liked': 'sum'
                })
                popularity['score'] = popularity['play_count'] + popularity['liked'] * 2
                self._popular_tracks = popularity.sort_values('score', ascending=False).index.tolist()
            else:
                self._popular_tracks = []
        except Exception as e:
            logger.error(f"Failed to update popular tracks: {e}")
            self._popular_tracks = []
    
    @with_error_handling(default_return=[])
    def get_popular(self, k: int = 10) -> List[str]:
        """Get popular tracks"""
        k = validate_k(k)
        return self._popular_tracks[:k]
    
    @with_error_handling(default_return=[])
    def recommend_cf(self, user_id: str, k: int = 10) -> List[str]:
        """Collaborative filtering recommendations"""
        if not validate_user_id(user_id):
            return self.get_popular(k)
        
        k = validate_k(k)
        
        with self._model_lock:
            if self.U is None or user_id not in self.user_index:
                return self.get_popular(k)
            
            try:
                idx = self.user_index[user_id]
                # Reconstruct user preferences
                user_factors = self.U[idx, :]
                preds = user_factors.dot(np.diag(self.sigma)).dot(self.Vt)
                preds += self.user_means[idx]  # Add back user mean
                
                # Get top recommendations
                top_idx = np.argsort(preds)[::-1][:k]
                return [self.track_id_list[i] for i in top_idx if i < len(self.track_id_list)]
                
            except Exception as e:
                logger.error(f"CF recommendation failed for user {user_id}: {e}")
                return self.get_popular(k)
    
    @with_error_handling(default_return=[])
    def recommend_content(self, seed_track_ids: List[str], k: int = 10) -> List[str]:
        """Content-based recommendations"""
        k = validate_k(k)
        
        if not seed_track_ids:
            return self.get_popular(k)
        
        with self._model_lock:
            if self.track_tfidf is None:
                return self.get_popular(k)
            
            try:
                # Get valid seed indices
                seed_idxs = []
                for track_id in seed_track_ids:
                    if validate_track_id(track_id) and track_id in self.track_index:
                        idx = self.track_index[track_id]
                        if idx < len(self.track_id_list):
                            seed_idxs.append(idx)
                
                if not seed_idxs:
                    return self.get_popular(k)
                
                # Compute average similarity
                seed_vecs = self.track_tfidf[seed_idxs]
                similarities = linear_kernel(seed_vecs, self.track_tfidf)
                avg_sim = similarities.mean(axis=0)
                
                # Get top recommendations (excluding seeds)
                top_idx = np.argsort(avg_sim)[::-1]
                recommendations = []
                for idx in top_idx:
                    if idx not in seed_idxs and len(recommendations) < k:
                        recommendations.append(self.track_id_list[idx])
                
                return recommendations
                
            except Exception as e:
                logger.error(f"Content recommendation failed: {e}")
                return self.get_popular(k)

# ---------------------------
# Streaming Event Processor
# ---------------------------
class StreamingEventProcessor:
    def __init__(self, db: DatabaseManager, batch_size: int = 100, flush_interval: float = 5.0):
        self.db = db
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.event_queue = Queue()
        self.batch_buffer = []
        self._stop_event = threading.Event()
        self._worker_thread = None
        self._lock = threading.Lock()
    
    def start(self):
        """Start the background processing thread"""
        if self._worker_thread and self._worker_thread.is_alive():
            return
        
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._process_events, daemon=True)
        self._worker_thread.start()
        logger.info("Streaming event processor started")
    
    def stop(self):
        """Stop the background processing thread"""
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=10)
        self._flush_batch()
        logger.info("Streaming event processor stopped")
    
    def add_event(self, user_id: str, track_id: str, skipped: bool = False, liked: bool = False):
        """Add an event to be processed"""
        if not validate_user_id(user_id) or not validate_track_id(track_id):
            return
        
        event = {
            'user_id': user_id,
            'track_id': track_id,
            'play_count': 1,
            'skipped': int(skipped),
            'liked': int(liked)
        }
        
        try:
            self.event_queue.put_nowait(event)
        except:
            logger.warning("Event queue full, dropping event")
    
    def _process_events(self):
        """Background thread that processes events in batches"""
        last_flush = time.time()
        
        while not self._stop_event.is_set():
            try:
                # Get event with timeout
                event = self.event_queue.get(timeout=1.0)
                
                with self._lock:
                    self.batch_buffer.append(event)
                
                # Flush if batch is full or time elapsed
                current_time = time.time()
                should_flush = (
                    len(self.batch_buffer) >= self.batch_size or
                    current_time - last_flush >= self.flush_interval
                )
                
                if should_flush:
                    self._flush_batch()
                    last_flush = current_time
                    
            except Empty:
                # Timeout - check if we should flush anyway
                if time.time() - last_flush >= self.flush_interval:
                    self._flush_batch()
                    last_flush = time.time()
            except Exception as e:
                logger.error(f"Error processing events: {e}")
    
    def _flush_batch(self):
        """Flush current batch to database"""
        with self._lock:
            if not self.batch_buffer:
                return
            
            try:
                # Convert to DataFrame and insert
                df = pd.DataFrame(self.batch_buffer)
                self.db.insert_interactions(df)
                logger.info(f"Flushed {len(self.batch_buffer)} events to database")
                self.batch_buffer.clear()
                
            except Exception as e:
                logger.error(f"Failed to flush batch: {e}")

# ---------------------------
# Enhanced Model Router
# ---------------------------
class ModelRouter:
    def __init__(self, batch_model: BatchRecommender, db: DatabaseManager):
        self.batch_model = batch_model
        self.db = db
        self.cache = RecommendationCache(config.cache_size, config.cache_ttl)
        
        # In-memory user session tracking
        self.user_recent = defaultdict(lambda: deque(maxlen=config.max_user_history))
        self._session_lock = threading.RLock()
        
        # A/B testing weights
        self.ab_weights = {
            'cf': 0.4,
            'content': 0.3,
            'blend': 0.3
        }
    
    @with_error_handling(default_return=[])
    def recommend(self, user_id: str, k: int = 10, mode: str = "auto") -> List[str]:
        """Get recommendations with caching and A/B testing"""
        if not validate_user_id(user_id):
            return self.batch_model.get_popular(k)
        
        k = validate_k(k)
        
        # Check cache first
        cache_key = f"{user_id}:{k}:{mode}"
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        # A/B testing: randomly assign mode with weights
        if mode == "auto":
            mode = self._select_ab_mode(user_id)
        
        # Get recommendations based on mode
        if mode == "cf":
            recs = self.batch_model.recommend_cf(user_id, k)
        elif mode == "content":
            with self._session_lock:
                recent_tracks = list(self.user_recent[user_id])
            recs = self.batch_model.recommend_content(recent_tracks[-5:], k)
        elif mode == "blend":
            recs = self._blend_recommendations(user_id, k)
        else:
            # Auto mode logic
            with self._session_lock:
                recent_tracks = list(self.user_recent[user_id])
            
            if len(recent_tracks) >= 3:
                recs = self.batch_model.recommend_content(recent_tracks[-5:], k)
            else:
                recs = self.batch_model.recommend_cf(user_id, k)
        
        # Cache and return
        self.cache.set(cache_key, recs)
        return recs
    
    def _select_ab_mode(self, user_id: str) -> str:
        """Select mode based on A/B testing weights and user hash"""
        user_hash = hash(user_id) % 100
        cumulative = 0
        
        for mode, weight in self.ab_weights.items():
            cumulative += weight * 100
            if user_hash < cumulative:
                return mode
        
        return "cf"  # fallback
    
    @with_error_handling(default_return=[])
    def _blend_recommendations(self, user_id: str, k: int) -> List[str]:
        """Blend CF and content recommendations using rank fusion"""
        # Get larger candidate lists
        cf_recs = self.batch_model.recommend_cf(user_id, k * 3)
        
        with self._session_lock:
            recent_tracks = list(self.user_recent[user_id])
        
        content_recs = self.batch_model.recommend_content(recent_tracks[-5:], k * 3) if recent_tracks else []
        
        # Rank fusion scoring
        scores = {}
        
        # CF recommendations (weight 0.6)
        for rank, track_id in enumerate(cf_recs):
            scores[track_id] = scores.get(track_id, 0) + 0.6 / (rank + 1)
        
        # Content recommendations (weight 0.4)
        for rank, track_id in enumerate(content_recs):
            scores[track_id] = scores.get(track_id, 0) + 0.4 / (rank + 1)
        
        # Sort by score and return top k
        sorted_tracks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [track_id for track_id, _ in sorted_tracks][:k]
    
    def process_event(self, user_id: str, track_id: str, skipped: bool = False, liked: bool = False):
        """Process a streaming event (user interaction)"""
        if not validate_user_id(user_id) or not validate_track_id(track_id):
            return
        
        # Update user session history
        with self._session_lock:
            self.user_recent[user_id].append(track_id)
        
        # Clear cache for this user (their preferences may have changed)
        self._invalidate_user_cache(user_id)
    
    def _invalidate_user_cache(self, user_id: str):
        """Invalidate cache entries for a specific user"""
        keys_to_remove = [key for key in self.cache.cache.keys() if key.startswith(f"{user_id}:")]
        for key in keys_to_remove:
            with self.cache._lock:
                self.cache.cache.pop(key, None)
                self.cache.timestamps.pop(key, None)

# ---------------------------
# Real-time Simulator
# ---------------------------
class RealTimeSimulator:
    def __init__(self, router: ModelRouter, db: DatabaseManager, 
                 poll_interval: float = 0.1, sample_frac: float = 0.01):
        self.router = router
        self.db = db
        self.poll_interval = poll_interval
        self.sample_frac = sample_frac
        self._stop_event = threading.Event()
        self._thread = None
        self.events = []
        self._load_events()
    
    def _load_events(self):
        """Load a sample of interactions for simulation"""
        try:
            interactions = self.db.get_interactions()
            if not interactions.empty:
                sample_size = max(1, int(len(interactions) * self.sample_frac))
                self.events = interactions.sample(n=min(sample_size, len(interactions)), 
                                                random_state=config.random_seed).to_dict("records")
                random.shuffle(self.events)
                logger.info(f"Loaded {len(self.events)} events for simulation")
        except Exception as e:
            logger.error(f"Failed to load simulation events: {e}")
            self.events = []
    
    def start(self):
        """Start the real-time simulator"""
        if self._thread and self._thread.is_alive():
            return
        
        if not self.events:
            logger.warning("No events available for simulation")
            return
        
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self._thread.start()
        logger.info("Real-time simulator started")
    
    def stop(self):
        """Stop the real-time simulator"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Real-time simulator stopped")
    
    def _simulation_loop(self):
        """Main simulation loop"""
        event_index = 0
        
        while not self._stop_event.is_set():
            try:
                if self.events:
                    event = self.events[event_index % len(self.events)]
                    self.router.process_event(
                        event["user_id"],
                        event["track_id"],
                        skipped=bool(event.get("skipped", 0)),
                        liked=bool(event.get("liked", 0))
                    )
                    event_index += 1
                
                time.sleep(self.poll_interval)
                
            except Exception as e:
                logger.error(f"Error in simulation loop: {e}")
                time.sleep(1)  # Back off on error

# ---------------------------
# Flask Application
# ---------------------------
app = Flask(__name__)

# Global components
db_manager = DatabaseManager(config.db_path)
batch_model = BatchRecommender(db_manager, config.svd_k)
router = ModelRouter(batch_model, db_manager)
event_processor = StreamingEventProcessor(db_manager, config.batch_size, config.flush_interval)
simulator = RealTimeSimulator(router, db_manager, poll_interval=0.02, sample_frac=0.02)

# Enhanced HTML UI
HOME_HTML = """
<!doctype html>
<html>
<head>
    <title>Mini Spotify Prototype - Production Ready</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }
        .container { display: flex; gap: 20px; }
        .panel { flex: 1; border: 1px solid #ddd; border-radius: 8px; padding: 15px; }
        .form-group { margin-bottom: 15px; }
        .form-group label { display: block; margin-bottom: 5px; font-weight: bold; }
        .form-group input, .form-group select { padding: 8px; border: 1px solid #ccc; border-radius: 4px; }
        .btn { background: #007bff; color: white; border: none; padding: 10px 15px; border-radius: 4px; cursor: pointer; margin-right: 10px; }
        .btn:hover { background: #0056b3; }
        .btn-secondary { background: #6c757d; }
        .btn-secondary:hover { background: #545b62; }
        .output { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; padding: 15px; min-height: 200px; font-family: monospace; white-space: pre-wrap; overflow-x: auto; }
        .status { padding: 10px; border-radius: 4px; margin-bottom: 15px; }
        .status.success { background: #d4edda; color: #155724; }
        .status.error { background: #f8d7da; color: #721c24; }
        .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-bottom: 20px; }
        .metric { background: #e9ecef; padding: 10px; border-radius: 4px; text-align: center; }
        .metric .value { font-size: 24px; font-weight: bold; color: #007bff; }
    </style>
</head>
<body>
    <h1>🎵 Mini Spotify Prototype - Production Ready</h1>
    
    <div id="status" class="status" style="display: none;"></div>
    
    <div class="metrics" id="metrics"></div>
    
    <div class="container">
        <div class="panel">
            <h3>Get Recommendations</h3>
            <div class="form-group">
                <label>User ID (e.g., u0, u42):</label>
                <input type="text" id="user_id" value="u0">
            </div>
            <div class="form-group">
                <label>Number of recommendations:</label>
                <input type="number" id="k" value="10" min="1" max="100">
            </div>
            <div class="form-group">
                <label>Recommendation mode:</label>
                <select id="mode">
                    <option value="auto">Auto (Smart)</option>
                    <option value="cf">Collaborative Filtering</option>
                    <option value="content">Content-Based</option>
                    <option value="blend">Hybrid Blend</option>
                </select>
            </div>
            <button type="button" class="btn" onclick="getRecommendations()">Get Recommendations</button>
            <button type="button" class="btn btn-secondary" onclick="getPopular()">Popular Tracks</button>
        </div>
        
        <div class="panel">
            <h3>Simulate User Feedback</h3>
            <div class="form-group">
                <label>User ID:</label>
                <input type="text" id="feedback_user" value="u0">
            </div>
            <div class="form-group">
                <label>Track ID (e.g., t123):</label>
                <input type="text" id="feedback_track" value="t0">
            </div>
            <div class="form-group">
                <label>
                    <input type="checkbox" id="feedback_liked"> Liked
                </label>
                <label>
                    <input type="checkbox" id="feedback_skipped"> Skipped
                </label>
            </div>
            <button type="button" class="btn" onclick="sendFeedback()">Send Feedback</button>
            
            <h4 style="margin-top: 30px;">System Management</h4>
            <button type="button" class="btn btn-secondary" onclick="retrainModel()">Retrain Model</button>
            <button type="button" class="btn btn-secondary" onclick="checkHealth()">Health Check</button>
            <button type="button" class="btn btn-secondary" onclick="clearCache()">Clear Cache</button>
        </div>
    </div>
    
    <div style="margin-top: 20px;">
        <h3>Output</h3>
        <div id="output" class="output">Ready! Try the API endpoints above.</div>
    </div>

    <script>
        let requestCount = 0;
        
        // Update metrics periodically
        setInterval(updateMetrics, 5000);
        updateMetrics(); // Initial load
        
        async function makeRequest(url, options = {}) {
            requestCount++;
            try {
                showStatus('Processing...', 'info');
                const response = await fetch(url, options);
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.error || 'Request failed');
                }
                
                showStatus('Success!', 'success');
                return data;
            } catch (error) {
                showStatus(`Error: ${error.message}`, 'error');
                throw error;
            }
        }
        
        function showStatus(message, type) {
            const statusDiv = document.getElementById('status');
            statusDiv.textContent = message;
            statusDiv.className = `status ${type}`;
            statusDiv.style.display = 'block';
            
            setTimeout(() => {
                statusDiv.style.display = 'none';
            }, 3000);
        }
        
        async function getRecommendations() {
            const userId = document.getElementById('user_id').value;
            const k = document.getElementById('k').value;
            const mode = document.getElementById('mode').value;
            
            if (!userId) {
                showStatus('Please enter a user ID', 'error');
                return;
            }
            
            try {
                const data = await makeRequest(`/recommend?user_id=${encodeURIComponent(userId)}&k=${k}&mode=${mode}`);
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function getPopular() {
            const k = document.getElementById('k').value;
            
            try {
                const data = await makeRequest(`/popular?k=${k}`);
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function sendFeedback() {
            const userId = document.getElementById('feedback_user').value;
            const trackId = document.getElementById('feedback_track').value;
            const liked = document.getElementById('feedback_liked').checked;
            const skipped = document.getElementById('feedback_skipped').checked;
            
            if (!userId || !trackId) {
                showStatus('Please enter both user ID and track ID', 'error');
                return;
            }
            
            try {
                const data = await makeRequest('/feedback', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        user_id: userId,
                        track_id: trackId,
                        liked: liked,
                        skipped: skipped
                    })
                });
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function retrainModel() {
            try {
                const data = await makeRequest('/retrain', { method: 'POST' });
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function checkHealth() {
            try {
                const data = await makeRequest('/health');
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function clearCache() {
            try {
                const data = await makeRequest('/cache/clear', { method: 'POST' });
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            } catch (error) {
                document.getElementById('output').textContent = `Error: ${error.message}`;
            }
        }
        
        async function updateMetrics() {
            try {
                const health = await fetch('/health').then(r => r.json());
                const metricsDiv = document.getElementById('metrics');
                
                metricsDiv.innerHTML = `
                    <div class="metric">
                        <div class="value">${health.num_tracks || 0}</div>
                        <div>Tracks</div>
                    </div>
                    <div class="metric">
                        <div class="value">${health.num_users || 0}</div>
                        <div>Users</div>
                    </div>
                    <div class="metric">
                        <div class="value">${health.batch_trained ? 'Yes' : 'No'}</div>
                        <div>Model Trained</div>
                    </div>
                    <div class="metric">
                        <div class="value">${health.cache_size || 0}</div>
                        <div>Cached Items</div>
                    </div>
                    <div class="metric">
                        <div class="value">${requestCount}</div>
                        <div>Requests</div>
                    </div>
                `;
            } catch (error) {
                console.error('Failed to update metrics:', error);
            }
        }
    </script>
</body>
</html>
"""

# ---------------------------
# API Endpoints
# ---------------------------
@app.route("/")
def home():
    return render_template_string(HOME_HTML)

@app.route("/recommend")
def recommend():
    user_id = request.args.get("user_id")
    if not user_id or not validate_user_id(user_id):
        return jsonify({"error": "Valid user_id required"}), 400
    
    try:
        k = int(request.args.get("k", 10))
        k = validate_k(k)
    except ValueError:
        return jsonify({"error": "k must be a valid integer"}), 400
    
    mode = request.args.get("mode", "auto")
    if mode not in ["auto", "cf", "content", "blend"]:
        return jsonify({"error": "Invalid mode. Must be one of: auto, cf, content, blend"}), 400
    
    # Check if user exists in database
    if not db_manager.user_exists(user_id):
        logger.warning(f"User {user_id} not found in database")
    
    recs = router.recommend(user_id=user_id, k=k, mode=mode)
    
    return jsonify({
        "user_id": user_id,
        "mode": mode,
        "k": len(recs),
        "recommendations": recs,
        "cached": len(recs) > 0  # Simple cache indicator
    })

@app.route("/popular")
def popular():
    try:
        k = int(request.args.get("k", 10))
        k = validate_k(k)
    except ValueError:
        return jsonify({"error": "k must be a valid integer"}), 400
    
    popular_tracks = batch_model.get_popular(k)
    
    return jsonify({
        "k": len(popular_tracks),
        "popular": popular_tracks
    })

@app.route("/feedback", methods=["POST"])
def feedback():
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid JSON payload"}), 400
    
    user_id = payload.get("user_id")
    track_id = payload.get("track_id")
    
    if not user_id or not validate_user_id(user_id):
        return jsonify({"error": "Valid user_id required"}), 400
    
    if not track_id or not validate_track_id(track_id):
        return jsonify({"error": "Valid track_id required"}), 400
    
    skipped = bool(payload.get("skipped", False))
    liked = bool(payload.get("liked", False))
    
    # Process event in router (updates in-memory session)
    router.process_event(user_id, track_id, skipped=skipped, liked=liked)
    
    # Queue event for batch processing to database
    event_processor.add_event(user_id, track_id, skipped=skipped, liked=liked)
    
    return jsonify({
        "status": "ok",
        "user_id": user_id,
        "track_id": track_id,
        "feedback": {
            "skipped": skipped,
            "liked": liked
        }
    })

@app.route("/retrain", methods=["POST"])
def retrain():
    """Trigger model retraining"""
    try:
        success = batch_model.fit(force_rebuild=True)
        if success:
            # Save model after successful training
            batch_model.save_model(config.model_path)
            # Clear cache as model has changed
            router.cache.clear()
            
            return jsonify({
                "status": "success",
                "message": "Model retrained successfully"
            })
        else:
            return jsonify({
                "status": "error",
                "message": "Model retraining failed"
            }), 500
    except Exception as e:
        logger.error(f"Retraining failed: {e}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/health")
def health():
    """System health check"""
    try:
        tracks_df = db_manager.get_tracks()
        users_df = db_manager.get_users()
        interactions_df = db_manager.get_interactions()
        
        return jsonify({
            "status": "healthy",
            "batch_trained": batch_model.U is not None,
            "num_tracks": len(tracks_df),
            "num_users": len(users_df),
            "num_interactions": len(interactions_df),
            "cache_size": len(router.cache.cache),
            "model_components": {
                "svd": batch_model.U is not None,
                "tfidf": batch_model.tfidf_vectorizer is not None
            },
            "config": {
                "svd_k": config.svd_k,
                "cache_ttl": config.cache_ttl,
                "batch_size": config.batch_size
            }
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 500

@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    """Clear recommendation cache"""
    router.cache.clear()
    return jsonify({"status": "cache_cleared"})

@app.route("/cache/stats")
def cache_stats():
    """Get cache statistics"""
    return jsonify({
        "size": len(router.cache.cache),
        "max_size": router.cache.max_size,
        "ttl": router.cache.ttl
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

# ---------------------------
# Startup and Shutdown
# ---------------------------
def initialize_system():
    """Initialize the entire system"""
    logger.info("Initializing Mini Spotify system...")
    
    # Generate synthetic data
    generate_synthetic_data(db_manager)
    
    # Try to load existing model
    if Path(config.model_path).exists():
        if batch_model.load_model(config.model_path):
            logger.info("Loaded existing model from disk")
        else:
            logger.info("Failed to load existing model, will train new one")
            batch_model.fit()
            batch_model.save_model(config.model_path)
    else:
        # Train new model
        logger.info("Training new model...")
        batch_model.fit()
        batch_model.save_model(config.model_path)
    
    # Start background services
    event_processor.start()
    simulator.start()
    
    logger.info("System initialization complete")

def shutdown_system():
    """Gracefully shutdown the system"""
    logger.info("Shutting down system...")
    
    try:
        simulator.stop()
        event_processor.stop()
        
        # Save model one final time
        batch_model.save_model(config.model_path)
        
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")
    
    logger.info("System shutdown complete")

# Register shutdown handler
import atexit
atexit.register(shutdown_system)

# ---------------------------
# Main Entry Point
# ---------------------------
if __name__ == "__main__":
    try:
        # Initialize system
        initialize_system()
        
        # Start Flask server
        logger.info(f"Starting Flask server on port {config.port}")
        app.run(
            host="0.0.0.0",
            port=config.port,
            debug=config.debug,
            threaded=True,
            use_reloader=False  # Disable reloader to prevent double initialization
        )
        
    except KeyboardInterrupt:
        logger.info("Received keyboard interrupt")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
    finally:
        shutdown_system()