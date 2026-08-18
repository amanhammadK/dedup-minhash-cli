import json, random, os, math
from pathlib import Path
from datetime import datetime, timedelta

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"

def gen_ecommerce(n=2000):
    random.seed(42)
    products = [
        {"name": "Wireless Bluetooth Headphones", "category": "Electronics", "base_price": 79.99, "avg_rating": 4.2},
        {"name": "USB-C Charging Cable", "category": "Cables", "base_price": 12.99, "avg_rating": 3.8},
        {"name": "Laptop Stand Adjustable", "category": "Computer Peripherals", "base_price": 34.99, "avg_rating": 4.0},
        {"name": "Mechanical Keyboard RGB", "category": "Computer Peripherals", "base_price": 89.99, "avg_rating": 4.3},
        {"name": "Webcam HD 1080p", "category": "Electronics", "base_price": 49.99, "avg_rating": 3.9},
        {"name": "Wireless Mouse Ergonomic", "category": "Computer Peripherals", "base_price": 29.99, "avg_rating": 4.1},
        {"name": "Monitor Light Bar", "category": "Lighting", "base_price": 44.99, "avg_rating": 4.0},
        {"name": "Desk Organizer Set", "category": "Office Supplies", "base_price": 24.99, "avg_rating": 3.7},
        {"name": "External SSD 1TB", "category": "Storage", "base_price": 99.99, "avg_rating": 4.5},
        {"name": "Phone Case MagSafe", "category": "Mobile Accessories", "base_price": 19.99, "avg_rating": 3.6},
        {"name": "Screen Protector Glass", "category": "Mobile Accessories", "base_price": 9.99, "avg_rating": 3.5},
        {"name": "Power Bank 20000mAh", "category": "Electronics", "base_price": 39.99, "avg_rating": 4.2},
        {"name": "HDMI Cable 4K", "category": "Cables", "base_price": 14.99, "avg_rating": 4.0},
        {"name": "Webcam Cover Slide", "category": "Mobile Accessories", "base_price": 5.99, "avg_rating": 3.4},
        {"name": "Cable Management Clips", "category": "Office Supplies", "base_price": 8.99, "avg_rating": 3.9},
        {"name": "Keyboard Wrist Rest", "category": "Computer Peripherals", "base_price": 16.99, "avg_rating": 3.8},
        {"name": "Monitor Arm Mount", "category": "Computer Peripherals", "base_price": 59.99, "avg_rating": 4.1},
        {"name": "USB Hub 7-Port", "category": "Electronics", "base_price": 24.99, "avg_rating": 3.7},
        {"name": "Desk Mat Extended", "category": "Office Supplies", "base_price": 18.99, "avg_rating": 4.0},
        {"name": "Webcam Ring Light", "category": "Lighting", "base_price": 22.99, "avg_rating": 3.6},
    ]
    review_templates = {
        5: ["Excellent product! Exceeded my expectations.", "Best purchase I've made. Highly recommend!",
            "Perfect quality and fast shipping.", "Love it! Works exactly as described.",
            "Amazing value for the price. Will buy again."],
        4: ["Good product overall. Minor issues with packaging.",
            "Works well for my needs. Solid build quality.",
            "Pretty good for the price. Would recommend.",
            "Happy with the purchase. Delivery was fast.",
            "Nice product. Could use better instructions."],
        3: ["It's okay. Does the job but nothing special.",
            "Average product. Expected better quality.",
            "Works but has some design flaws.",
            "Mediocre at best. There are better options.",
            "Not bad but not great either."],
        2: ["Disappointed with the quality. Feels cheap.",
            "Product broke after a week of use.",
            "Not as described. Poor build quality.",
            "Would not recommend. Waste of money.",
            "Defective product. Had to return it."],
        1: ["Terrible product. Don't buy this.",
            "Completely broken on arrival. Worst experience.",
            "Scam product. Nothing works as advertised.",
            "Garbage. Requested refund immediately.",
            "Absolute junk. Avoid at all costs."]
    }
    user_rating_tendency = {}
    out = []
    base_time = datetime(2024, 1, 1)
    for i in range(n):
        prod = random.choice(products)
        user_id = f"buyer_{random.randint(10000, 99999)}"
        if user_id not in user_rating_tendency:
            user_rating_tendency[user_id] = random.gauss(0, 0.5)
        user_bias = user_rating_tendency[user_id]
        price = round(prod["base_price"] * random.uniform(0.8, 1.3), 2)
        rating_base = prod["avg_rating"] + user_bias + random.gauss(0, 0.8)
        rating = max(1, min(5, round(rating_base)))
        if random.random() < 0.02:
            rating = random.choice([1, 5])
        review_time = base_time + timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
        verified = random.random() < (0.85 if rating >= 4 else 0.65)
        helpful = int(random.lognormvariate(1.5, 1.0) if rating in [1, 5] else random.lognormvariate(1.0, 0.8))
        total_votes = helpful + random.randint(0, max(1, helpful // 2))
        out.append({
            "id": f"rev_{i:06d}",
            "product_name": prod["name"],
            "category": prod["category"],
            "rating": rating,
            "review_title": random.choice(["Excellent", "Good", "Average", "Poor", "Terrible"]),
            "review_text": random.choice(review_templates[rating]),
            "user_id": user_id,
            "verified_purchase": verified,
            "helpful_votes": min(helpful, 1000),
            "total_votes": min(total_votes, 1500),
            "review_date": review_time.isoformat(),
            "price": price,
            "brand": f"Brand_{random.randint(1, 30)}",
            "product_id": f"prod_{random.randint(1000, 9999)}",
            "sentiment": "positive" if rating >= 4 else "negative" if rating <= 2 else "neutral",
            "text_length": len(random.choice(review_templates[rating])),
            "is_verified_helpful": verified and helpful > 10,
            "helpfulness_ratio": round(helpful / max(total_votes, 1), 3),
            "hour_of_day": review_time.hour,
            "day_of_week": review_time.strftime("%A"),
            "is_weekend": review_time.weekday() >= 5,
            "price_tier": "Budget" if price < 20 else "Mid" if price < 60 else "Premium",
        })
    return out

def main():
    data = gen_ecommerce()
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / "dataset.json"
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Generated {len(data)} e-commerce product review records")
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
