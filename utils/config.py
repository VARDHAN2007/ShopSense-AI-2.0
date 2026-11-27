"""Application configuration and constants."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "ShopSense AI"
APP_VERSION = "2.0"
APP_TAGLINE = "Find Your Perfect Product with AI"
APP_SUBTITLE = "Smart recommendations. Better decisions. Personalized shopping."

DATA_PATH = os.getenv("PRODUCT_DATA_PATH", "data/products.csv")
PRODUCT_DB_PATH = os.getenv("PRODUCT_DB_PATH", "data/products.db")
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "vectorstore/faiss_index")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

CATEGORIES = [
    "Smartphones", "Laptops", "Headphones", "Smartwatches", "Gaming Accessories",
    "Speakers", "Keyboards", "Monitors", "Tablets", "Cameras",
]

CATEGORY_ICONS = {
    "Smartphones": "📱",
    "Laptops": "💻",
    "Headphones": "🎧",
    "Smartwatches": "⌚",
    "Gaming Accessories": "🎮",
    "Speakers": "🔊",
    "Keyboards": "⌨️",
    "Monitors": "🖥️",
    "Tablets": "📲",
    "Cameras": "📷",
}

THEMES = {
    "dark": {
        "label": "Dark",
        "bg": "#0B1220",
        "bg_soft": "#111A2E",
        "card": "#162238",
        "card_glass": "rgba(22,34,56,0.78)",
        "text": "#E6EDF7",
        "muted": "#9FB0C9",
        "border": "rgba(148,163,184,0.18)",
        "primary": "#3B82F6",
        "secondary": "#60A5FA",
        "accent": "#8B5CF6",
        "success": "#22C55E",
        "warning": "#F59E0B",
        "shadow": "0 10px 30px rgba(0,0,0,0.35)",
        "gradient": "linear-gradient(135deg, #0B1220 0%, #172554 45%, #3B0764 100%)",
        "hero_gradient": "linear-gradient(135deg, rgba(59,130,246,0.18), rgba(139,92,246,0.18))",
        "input_bg": "#0F172A",
    },
    "light": {
        "label": "Light",
        "bg": "#F5F7FB",
        "bg_soft": "#FFFFFF",
        "card": "#FFFFFF",
        "card_glass": "rgba(255,255,255,0.85)",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "rgba(15,23,42,0.08)",
        "primary": "#2563EB",
        "secondary": "#3B82F6",
        "accent": "#7C3AED",
        "success": "#16A34A",
        "warning": "#D97706",
        "shadow": "0 10px 30px rgba(15,23,42,0.08)",
        "gradient": "linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 100%)",
        "hero_gradient": "linear-gradient(135deg, rgba(37,99,235,0.10), rgba(124,58,237,0.10))",
        "input_bg": "#FFFFFF",
    },
}
