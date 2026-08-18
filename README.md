# E-Commerce Product Reviews 2M

[![TypeScript](https://img.shields.io/badge/typescript-5.0+-3178C6.svg?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Pandas](https://img.shields.io/badge/pandas-2.0+-150458.svg?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/license-commercial-FF6B6B.svg?style=for-the-badge)](LICENSE)

> E-commerce review intelligence platform with 2M+ product reviews, sentiment trends, feature-level analysis, fake review detection, and rating prediction.

---

## Overview

E-Commerce Product Reviews 2M is a comprehensive review analytics platform built on a dataset of 2,000,000+ product reviews. It provides sentiment trend analysis, feature-level insights, fake review detection, competitor comparison, and rating prediction -- all accessible through a TypeScript core API with MCP server integration.

### Key Features

- **2M+ Reviews** -- Large-scale e-commerce review dataset
- **Sentiment Trend Analysis** -- Weekly sentiment shifts and category breakdowns
- **Feature-Level Analysis** -- Product feature sentiment drivers (positive/negative)
- **Fake Review Detection** -- Multi-signal fraud scoring (duplicate text, burst users, engagement)
- **Competitor Comparison** -- Category-level rating and sentiment benchmarking
- **Rating Prediction** -- Ridge regression model with R-squared evaluation
- **MCP Server** -- Tool-based access for AI agent workflows
- **Query Engine** -- Filter, sort, and paginate across all reviews

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Client Applications                           │
│                  (API / MCP / Analytics)                          │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                     MCP Server (stdio)                            │
│                   src/mcpServer.ts                                │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│           Review Intelligence Engine (src/core.ts)                │
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Data Layer                                                 │  │
│  │  ├── JSON Dataset (2M+ reviews)                             │  │
│  │  ├── Query Engine (filter, sort, paginate)                  │  │
│  │  └── Statistics (numeric + categorical)                     │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Analytics Modules                                          │  │
│  │  ├── Sentiment Trends (weekly, by category)                 │  │
│  │  ├── Feature-Level Analysis (unigrams + bigrams)            │  │
│  │  ├── Fake Review Detection (multi-signal scoring)           │  │
│  │  ├── Competitor Comparison (category benchmarking)          │  │
│  │  └── Rating Prediction (ridge regression)                   │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Dataset Schema

| Field | Type | Description |
|---|---|---|
| `id` | string | Review ID |
| `product_id` | string | Product identifier |
| `user_id` | string | Reviewer identifier |
| `category` string | Product category |
| `rating` | number | 1-5 star rating |
| `review_text` | string | Full review text |
| `review_date` | string | Review timestamp |
| `verified_purchase` | boolean | Verified buyer |
| `helpful_votes` | number | Helpful upvotes |
| `total_votes` | number | Total votes |
| `price` | number | Product price |

---

## Installation

### From Source

```bash
git clone https://github.com/amanhammadK/e-commerce-product-reviews-2m.git
cd e-commerce-product-reviews-2m

# TypeScript
npm install

# Python
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Docker

```bash
docker build -t e-commerce-reviews:latest .
docker run -p 8080:8080 e-commerce-reviews:latest
```

---

## Quick Start

### TypeScript API

```typescript
import { sentimentTrends, featureLevelAnalysis, fakeReviewDetection } from "./src/core";

// Sentiment trend analysis
const trends = await sentimentTrends();
console.log(trends.sentimentDistribution);
console.log(trends.sentimentShift);

// Feature-level insights
const features = await featureLevelAnalysis();
console.log(features.positiveDrivers);
console.log(features.negativeDrivers);

// Fake review detection
const fraud = await fakeReviewDetection();
console.log(`${fraud.flaggedReviews} flagged out of ${fraud.totalReviews}`);
```

### CLI

```bash
npm start
```

---

## API Reference

### `sentimentTrends()`

Weekly sentiment trends and category-level breakdowns.

**Returns:**

```typescript
{
  totalReviews: number;
  sentimentDistribution: {
    positive: number;
    neutral: number;
    negative: number;
  };
  positiveSharePct: number;
  avgRating: number;
  weeklyTrend: Array<{
    week: string;
    reviews: number;
    avgRating: number;
    positiveSharePct: number;
    negativeSharePct: number;
  }>;
  sentimentShift: {
    direction: "improving" | "declining" | "stable";
    positiveShareDeltaPct: number;
  } | null;
  byCategory: Array<{
    category: string;
    reviews: number;
    avgRating: number;
    positiveSharePct: number;
  }>;
}
```

### `featureLevelAnalysis()`

Unigram and bigram feature sentiment analysis.

**Returns:**

```typescript
{
  featureCount: number;
  positiveDrivers: Array<{
    feature: string;
    mentions: number;
    avgRating: number;
    sentiment: "positive" | "negative" | "neutral";
    topCategories: string[];
  }>;
  negativeDrivers: Array<{...}>;
  mostMentioned: Array<{...}>;
  byCategoryTopFeatures: Record<string, Array<{...}>>;
}
```

### `fakeReviewDetection()`

Multi-signal fake review identification.

| Signal | Score | Description |
|---|---|---|
| `duplicate_text` | +1.5 | Same text appears 2-5 times |
| `unverified_positive` | +1.5 | 4-5 star without verified purchase |
| `suspiciously_low_engagement` | +1.0 | 5 star with 0 votes |
| `user_single_product_burst` | +1.5 | 8+ reviews for single product |

**Returns:**

```typescript
{
  totalReviews: number;
  flaggedReviews: number;
  flaggedSharePct: number;
  duplicateTextTemplates: Array<{text: string, occurrences: number}>;
  burstUserAccounts: Array<{user: string, reviews: number}>;
  topFlagged: Array<{id: string, score: number, reasons: string[]}>;
}
```

### `competitorComparison(params?)`

Category-level rating and sentiment benchmarking.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `params.groupBy` | `string` | `"category"` | Grouping field |

### `ratingPrediction()`

Ridge regression rating prediction model.

**Returns:**

```typescript
{
  method: "multivariate_linear_regression";
  samples: number;
  coefficients: Record<string, number>;
  topDrivers: Array<{feature: string, coefficient: number}>;
  rSquared: number;
  mae: number;
  baseline: {strategy: string, mae: number};
  modelImprovementOverBaselinePct: number;
}
```

### `query(filters, limit, offset, sortBy?, sortDir?)`

General-purpose review querying.

### `stats(fields?)`

Descriptive statistics for numeric and categorical fields.

---

## Feature Engineering

The rating prediction model uses these features:

| Feature | Type | Description |
|---|---|---|
| `verified` | binary | Verified purchase (0/1) |
| `text_length` | normalized | Review length (0-1 scale) |
| `helpful_ratio` | ratio | helpful_votes / total_votes |
| `premium` | binary | Price >= $60 |
| `mid` | binary | Price $20-$60 |

---

## Testing

```bash
npm test
pytest tests/ -v
```

---

## Project Structure

```
e-commerce-product-reviews-2m/
├── src/
│   ├── core.ts              # Review intelligence engine (414 lines)
│   ├── index.ts             # Entry point
│   ├── mcpServer.ts         # MCP server
│   └── validation.ts        # Input validation
├── data/
│   └── dataset.json         # 2M+ review records
├── scripts/                 # Data generation scripts
├── tests/                   # Test suite
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

Commercial License. See [LICENSE](LICENSE) for details.

---

<p align="center"><i>E-Commerce Product Reviews 2M -- Enterprise Review Intelligence v1.0.0</i></p>
