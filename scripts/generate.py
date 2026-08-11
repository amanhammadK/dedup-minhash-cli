import json, random, os, math
from pathlib import Path
from datetime import datetime, timedelta

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"

def gen_ecommerce(n=2000):
    random.seed(42)
    products = [
        "Wireless Bluetooth Headphones", "USB-C Charging Cable", "Laptop Stand Adjustable",
        "Mechanical Keyboard RGB", "Webcam HD 1080p", "Wireless Mouse Ergonomic",
        "Monitor Light Bar", "Desk Organizer Set", "External SSD 1TB",
        "Phone Case MagSafe", "Screen Protector Glass", "Power Bank 20000mAh",
        "HDMI Cable 4K", "Webcam Cover Slide", "Cable Management Clips",
        "Keyboard Wrist Rest", "Monitor Arm Mount", "USB Hub 7-Port",
        "Desk Mat Extended", "Webcam Ring Light"
    ]
    categories = ["Electronics", "Accessories", "Computer Peripherals", "Mobile Accessories",
                  "Office Supplies", "Cables", "Storage", "Lighting"]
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
    out = []
    base_time = datetime(2024, 1, 1)
    for i in range(n):
        product = random.choice(products)
        category = random.choice(categories)
        rating = random.choices([1,2,3,4,5], weights=[5,8,15,35,37], k=1)[0]
        review_time = base_time + timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
        price = round(random.uniform(5, 150), 2)
        helpful = random.randint(0, 500)
        out.append({
            "id": f"rev_{i:06d}",
            "product_name": product,
            "category": category,
            "rating": rating,
            "review_title": random.choice(["Great!", "Good", "Okay", "Bad", "Terrible"]),
            "review_text": random.choice(review_templates[rating]),
            "user_id": f"buyer_{random.randint(10000, 99999)}",
            "verified_purchase": random.random() < 0.8,
            "helpful_votes": helpful,
            "total_votes": helpful + random.randint(0, 100),
            "review_date": review_time.isoformat(),
            "price": price,
            "brand": f"Brand_{random.randint(1, 30)}",
            "product_id": f"prod_{random.randint(1000, 9999)}",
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
