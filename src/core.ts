import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DATA_PATH = join(__dirname, "..", "data", "dataset.json");

export interface DataRecord { [key: string]: any; }

function load(): DataRecord[] {
  try {
    return JSON.parse(readFileSync(DATA_PATH, "utf-8"));
  } catch {
    return [];
  }
}

function numericValues(rows: DataRecord[], field: string): number[] {
  return rows.map((r) => r[field]).filter((v) => typeof v === "number" && !isNaN(v));
}

function mean(vals: number[]): number { return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0; }
function stddev(vals: number[]): number {
  if (vals.length < 2) return 0;
  const m = mean(vals);
  return Math.sqrt(vals.reduce((s, v) => s + (v - m) ** 2, 0) / (vals.length - 1));
}
function percentile(vals: number[], p: number): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (idx - lo);
}
function median(vals: number[]): number { return percentile(vals, 50); }
function round(n: number | null | undefined, dp = 2): number | null {
  if (n == null || isNaN(n)) return null;
  return Math.round(n * 10 ** dp) / 10 ** dp;
}
function sentimentOf(rating: number): "positive" | "neutral" | "negative" {
  return rating >= 4 ? "positive" : rating <= 2 ? "negative" : "neutral";
}
function priceTierOf(price: number): string {
  return price < 20 ? "Budget" : price < 60 ? "Mid" : "Premium";
}
function dateParts(ts: string): { week: string; hour: number; weekday: number; isWeekend: boolean } {
  const d = new Date(ts);
  const iso = isNaN(d.getTime()) ? "" : d.toISOString();
  const hour = isNaN(d.getTime()) ? 0 : d.getHours();
  const weekday = isNaN(d.getTime()) ? 0 : d.getDay();
  const firstDay = new Date(d.getTime() - weekday * 86400000);
  const week = `${firstDay.getFullYear()}-${String(firstDay.getMonth() + 1).padStart(2, "0")}-${String(firstDay.getDate()).padStart(2, "0")}`;
  return { week, hour, weekday, isWeekend: weekday >= 5 };
}
const STOPWORDS = new Set(["the", "and", "for", "with", "was", "are", "this", "that", "have", "has", "had", "its", "it's", "but", "not", "you", "your", "my", "me", "i", "it", "of", "on", "in", "to", "is", "a", "an", "very", "really", "just", "so", "as", "at", "be", "by", "from", "or", "than", "then", "they", "them", "their", "we", "our", "us", "all", "any", "do", "did", "does", "can", "could", "would", "should", "will", "was", "were", "been", "get", "got", "one", "two", "there", "here", "what", "when", "where", "why", "how", "more", "most", "some", "such", "no", "nor", "too", "up", "out", "over", "after", "before", "while", "about", "also", "been", "best", "good", "great", "nice", "love", "liked", "like", "work", "works", "works", "product", "products", "bought", "buy", "purchase", "review"]);

function tokens(text: string): string[] {
  return (text || "").toLowerCase().replace(/[^a-z0-9\s-]/g, " ").split(/\s+/).filter((t) => t.length >= 3 && !STOPWORDS.has(t));
}
function bigrams(text: string): string[] {
  const t = tokens(text);
  const out: string[] = [];
  for (let i = 0; i < t.length - 1; i++) out.push(`${t[i]} ${t[i + 1]}`);
  return out;
}

export interface QueryResult {
  total: number;
  returned: number;
  offset: number;
  records: DataRecord[];
}

export async function query(
  filters: DataRecord = {},
  limit = 25,
  offset = 0,
  sortBy?: string,
  sortDir: "asc" | "desc" = "asc"
): Promise<QueryResult> {
  let rows = load();
  for (const [key, value] of Object.entries(filters)) {
    rows = rows.filter((r) => String(r[key]) === String(value));
  }
  if (sortBy) {
    rows.sort((a, b) => {
      const va = a[sortBy], vb = b[sortBy];
      if (va === vb) return 0;
      const cmp = va < vb ? -1 : 1;
      return sortDir === "asc" ? cmp : -cmp;
    });
  }
  const total = rows.length;
  const records = rows.slice(offset, offset + limit);
  return { total, returned: records.length, offset, records };
}

export async function getRecord(idValue: string, idField = "id"): Promise<DataRecord | null> {
  const rows = load();
  return rows.find((r) => String(r[idField]) === String(idValue)) ?? null;
}

export async function stats(fields?: string[]): Promise<DataRecord> {
  const rows = load();
  const numeric: Record<string, number[]> = {};
  const categorical: Record<string, Record<string, number>> = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r)) {
      if (fields && !fields.includes(k)) continue;
      if (typeof v === "number" && !isNaN(v)) {
        (numeric[k] = numeric[k] || []).push(v);
      } else if (typeof v === "string" || typeof v === "boolean") {
        const key = String(v);
        if (!categorical[k]) categorical[k] = {};
        categorical[k][key] = (categorical[k][key] || 0) + 1;
      }
    }
  }
  const numericFields: Record<string, any> = {};
  for (const [k, vals] of Object.entries(numeric)) {
    numericFields[k] = {
      min: round(Math.min(...vals)), max: round(Math.max(...vals)),
      mean: round(mean(vals)), median: round(median(vals)),
      stddev: round(stddev(vals)), p25: round(percentile(vals, 25)),
      p75: round(percentile(vals, 75)), p95: round(percentile(vals, 95)),
    };
  }
  return { count: rows.length, numericFields, categoricalFields: categorical };
}

/* ------------------------- Review Intelligence ------------------------- */

export async function sentimentTrends(): Promise<DataRecord> {
  const rows = load();
  const weekly: Record<string, { positive: number; neutral: number; negative: number; ratingSum: number; count: number }> = {};
  const byCategory: Record<string, { positive: number; negative: number; neutral: number; ratingSum: number; count: number }> = {};
  for (const r of rows) {
    const rating = Number(r.rating);
    const sent = sentimentOf(rating);
    const w = dateParts(String(r.review_date)).week;
    const c = String(r.category);
    if (w) {
      (weekly[w] = weekly[w] || { positive: 0, neutral: 0, negative: 0, ratingSum: 0, count: 0 });
      weekly[w][sent] = (weekly[w][sent] || 0) + 1;
      weekly[w].ratingSum += rating;
      weekly[w].count += 1;
    }
    (byCategory[c] = byCategory[c] || { positive: 0, neutral: 0, negative: 0, ratingSum: 0, count: 0 });
    byCategory[c][sent] = (byCategory[c][sent] || 0) + 1;
    byCategory[c].ratingSum += rating;
    byCategory[c].count += 1;
  }
  const trend = Object.entries(weekly).sort((a, b) => a[0].localeCompare(b[0])).map(([week, s]) => ({
    week,
    reviews: s.count,
    avgRating: round(s.ratingSum / s.count),
    positiveSharePct: round((s.positive / s.count) * 100),
    negativeSharePct: round((s.negative / s.count) * 100),
  }));
  const positive = rows.filter((r) => Number(r.rating) >= 4).length;
  const negative = rows.filter((r) => Number(r.rating) <= 2).length;
  const byCategoryOut = Object.entries(byCategory).map(([c, s]) => ({
    category: c, reviews: s.count, avgRating: round(s.ratingSum / s.count),
    positiveSharePct: round((s.positive / s.count) * 100), negativeSharePct: round((s.negative / s.count) * 100),
  })).sort((a, b) => b.avgRating! - a.avgRating!);
  const recentTrend = trend.slice(-6);
  const first = trend.length ? trend[0] : null;
  const last = trend.length ? trend[trend.length - 1] : null;
  return {
    totalReviews: rows.length,
    sentimentDistribution: { positive, neutral: rows.length - positive - negative, negative },
    positiveSharePct: round((positive / rows.length) * 100),
    avgRating: round(mean(numericValues(rows, "rating"))),
    weeklyTrend: trend,
    sentimentShift: first && last ? { direction: (last.positiveSharePct ?? 0) - (first.positiveSharePct ?? 0) > 1 ? "improving" : (first.positiveSharePct ?? 0) - (last.positiveSharePct ?? 0) > 1 ? "declining" : "stable", positiveShareDeltaPct: round((last.positiveSharePct ?? 0) - (first.positiveSharePct ?? 0)) } : null,
    recentWeeks: recentTrend,
    byCategory: byCategoryOut,
  };
}

export async function featureLevelAnalysis(): Promise<DataRecord> {
  const rows = load();
  const featureStats: Record<string, { mentions: number; ratingSum: number; count: number; categoryCount: Record<string, number> }> = {};
  for (const r of rows) {
    const rating = Number(r.rating);
    const features = new Set([...tokens(String(r.review_text)), ...bigrams(String(r.review_text))]);
    const cat = String(r.category);
    for (const f of features) {
      const cur = featureStats[f] || { mentions: 0, ratingSum: 0, count: 0, categoryCount: {} };
      cur.mentions += 1;
      cur.ratingSum += rating;
      cur.count += 1;
      cur.categoryCount[cat] = (cur.categoryCount[cat] || 0) + 1;
      featureStats[f] = cur;
    }
  }
  const features = Object.entries(featureStats)
    .filter(([, s]) => s.mentions >= 15)
    .map(([feature, s]) => ({
      feature,
      mentions: s.mentions,
      avgRating: round(s.ratingSum / s.count),
      sentiment: s.ratingSum / s.count >= 4 ? "positive" : s.ratingSum / s.count <= 2.5 ? "negative" : "neutral",
      topCategories: Object.entries(s.categoryCount).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([c]) => c),
    }));
  const positiveDrivers = features.filter((f) => f.sentiment === "positive").sort((a, b) => b.avgRating! - a.avgRating!).slice(0, 12);
  const negativeDrivers = features.filter((f) => f.sentiment === "negative").sort((a, b) => a.avgRating! - b.avgRating!).slice(0, 12);
  return {
    featureCount: features.length,
    positiveDrivers,
    negativeDrivers,
    mostMentioned: [...features].sort((a, b) => b.mentions - a.mentions).slice(0, 12),
    byCategoryTopFeatures: (() => {
      const cats = [...new Set(rows.map((r) => String(r.category)))];
      const out: DataRecord = {};
      for (const c of cats) {
        out[c] = features.filter((f) => f.topCategories.includes(c)).sort((a, b) => b.mentions - a.mentions).slice(0, 5);
      }
      return out;
    })(),
  };
}

export async function fakeReviewDetection(): Promise<DataRecord> {
  const rows = load();
  const textCounts: Record<string, number> = {};
  const textRatings: Record<string, number[]> = {};
  for (const r of rows) {
    const t = String(r.review_text).trim();
    textCounts[t] = (textCounts[t] || 0) + 1;
    (textRatings[t] = textRatings[t] || []).push(Number(r.rating));
  }
  const userStats: Record<string, { count: number; ratings: number[]; verified: number; helpful: number; productIds: Set<string>; textSet: Set<string> }> = {};
  for (const r of rows) {
    const u = String(r.user_id);
    const cur = userStats[u] || { count: 0, ratings: [], verified: 0, helpful: 0, productIds: new Set(), textSet: new Set() };
    cur.count += 1;
    cur.ratings.push(Number(r.rating));
    if (r.verified_purchase === true || r.verified_purchase === "true") cur.verified += 1;
    cur.helpful += Number(r.helpful_votes) || 0;
    cur.productIds.add(String(r.product_id));
    cur.textSet.add(String(r.review_text).trim());
    userStats[u] = cur;
  }
  const flagged: DataRecord[] = [];
  const duplicateText: DataRecord[] = [];
  for (const r of rows) {
    const t = String(r.review_text).trim();
    let score = 0;
    const reasons: string[] = [];
    const sameTextCount = textCounts[t];
    if (sameTextCount >= 2 && sameTextCount <= 5) { score += 1.5; reasons.push(`duplicate_text_x${sameTextCount}`); }
    if (!(r.verified_purchase === true || r.verified_purchase === "true") && Number(r.rating) >= 4) { score += 1.5; reasons.push("unverified_positive"); }
    if (Number(r.rating) === 5 && (Number(r.helpful_votes) === 0) && Number(r.total_votes) === 0) { score += 1.0; reasons.push("suspiciously_low_engagement"); }
    const us = userStats[String(r.user_id)];
    if (us && us.count >= 8 && us.productIds.size === 1) { score += 1.5; reasons.push("user_single_product_burst"); }
    if (score >= 1.5) {
      flagged.push({ id: r.id, user_id: r.user_id, product_id: r.product_id, rating: r.rating, verified: r.verified_purchase, score: round(score), reasons });
    }
    if (sameTextCount >= 2) duplicateText.push({ text: t.slice(0, 80), occurrences: sameTextCount, ratings: [...new Set(textRatings[t])] });
  }
  flagged.sort((a, b) => Number(b.score ?? 0) - Number(a.score ?? 0));
  const burstUsers = Object.entries(userStats).filter(([, s]) => s.count >= 10 && s.productIds.size <= 2)
    .map(([u, s]) => ({ user: u, reviews: s.count, distinctProducts: s.productIds.size, ratingRange: [Math.min(...s.ratings), Math.max(...s.ratings)], verifiedSharePct: round((s.verified / s.count) * 100) }));
  return {
    totalReviews: rows.length,
    flaggedReviews: flagged.length,
    flaggedSharePct: round((flagged.length / rows.length) * 100),
    duplicateTextTemplates: duplicateText.slice(0, 10),
    duplicateTextGroupCount: Object.values(textCounts).filter((c) => c >= 2).length,
    burstUserAccounts: burstUsers.slice(0, 10),
    topFlagged: flagged.slice(0, 10),
  };
}

export async function competitorComparison(params: any = {}): Promise<DataRecord> {
  const rows = load();
  const groupBy = params.groupBy || "category";
  const groups: Record<string, DataRecord[]> = {};
  for (const r of rows) {
    const key = String(r[groupBy] || "unknown");
    (groups[key] = groups[key] || []).push(r);
  }
  const comparison: DataRecord[] = [];
  for (const [key, group] of Object.entries(groups)) {
    const ratings = numericValues(group, "rating");
    const helpful = numericValues(group, "helpful_votes");
    const verified = group.filter((r) => r.verified_purchase === true || r.verified_purchase === "true").length;
    const pos = group.filter((r) => Number(r.rating) >= 4).length;
    const neg = group.filter((r) => Number(r.rating) <= 2).length;
    comparison.push({
      key,
      reviews: group.length,
      avgRating: round(mean(ratings)),
      ratingStddev: round(stddev(ratings)),
      fiveStarSharePct: round((group.filter((r) => Number(r.rating) === 5).length / group.length) * 100),
      positiveSharePct: round((pos / group.length) * 100),
      negativeSharePct: round((neg / group.length) * 100),
      verifiedSharePct: round((verified / group.length) * 100),
      avgHelpfulVotes: round(mean(helpful)),
    });
  }
  comparison.sort((a, b) => b.avgRating! - a.avgRating!);
  return {
    groupBy,
    leaders: comparison.slice(0, 5),
    laggards: comparison.slice(-5).reverse(),
    comparison,
    marketConcentration: {
      topEntityReviewsSharePct: round((comparison[0]?.reviews || 0) / rows.length * 100),
    },
  };
}

export async function ratingPrediction(): Promise<DataRecord> {
  const rows = load();
  const features = ["verified", "text_length", "helpful_ratio", "premium", "mid"];
  const X: number[][] = [];
  const y: number[] = [];
  for (const r of rows) {
    const verified = r.verified_purchase === true || r.verified_purchase === "true" ? 1 : 0;
    const textLength = Math.min(1, (String(r.review_text).length || 0) / 300);
    const helpfulRatio = (Number(r.total_votes) || 0) > 0 ? (Number(r.helpful_votes) || 0) / Number(r.total_votes) : 0;
    const price = Number(r.price) || 0;
    const premium = price >= 60 ? 1 : 0;
    const mid = price >= 20 && price < 60 ? 1 : 0;
    X.push([1, verified, textLength, helpfulRatio, premium, mid]);
    y.push(Number(r.rating));
  }
  const n = X.length;
  const dims = X[0].length;
  const beta: number[] = new Array(dims).fill(0);
  const XtX: number[][] = Array.from({ length: dims }, () => new Array(dims).fill(0));
  const Xty: number[] = new Array(dims).fill(0);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dims; d++) {
      Xty[d] += X[i][d] * y[i];
      for (let e = 0; e < dims; e++) XtX[d][e] += X[i][d] * X[i][e];
    }
  }
  const ridge = 1e-4;
  for (let d = 0; d < dims; d++) XtX[d][d] += ridge;
  for (let col = 0; col < dims; col++) {
    const pivot = XtX[col][col];
    if (Math.abs(pivot) < 1e-12) continue;
    for (let row = 0; row < dims; row++) {
      if (row === col) continue;
      const factor = XtX[row][col] / pivot;
      for (let k = 0; k < dims; k++) XtX[row][k] -= factor * XtX[col][k];
      Xty[row] -= factor * Xty[col];
    }
  }
  for (let d = 0; d < dims; d++) beta[d] = Math.abs(XtX[d][d]) > 1e-12 ? Xty[d] / XtX[d][d] : 0;
  let ssRes = 0, ssTot = 0;
  const my = mean(y);
  for (let i = 0; i < n; i++) {
    const pred = beta.reduce((s, b, d) => s + b * X[i][d], 0);
    ssRes += (pred - y[i]) ** 2;
    ssTot += (y[i] - my) ** 2;
  }
  const r2 = ssTot ? 1 - ssRes / ssTot : 0;
  const naiveBaseline = mean(y);
  const mae = (() => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const pred = beta.reduce((sum, b, d) => sum + b * X[i][d], 0);
      s += Math.abs(pred - y[i]);
    }
    return s / n;
  })();
  const naiveMae = n ? y.reduce((s, v) => s + Math.abs(v - naiveBaseline), 0) / n : 0;
  const coefficients: DataRecord = {};
  beta.forEach((b, i) => { coefficients[i === 0 ? "intercept" : features[i - 1]] = round(b, 4); });
  const topDrivers = Object.entries(coefficients).filter(([k]) => k !== "intercept").sort((a, b) => Math.abs(Number(b[1])) - Math.abs(Number(a[1]))).map(([k, v]) => ({ feature: k, coefficient: v }));
  return {
    method: "multivariate_linear_regression",
    samples: n,
    coefficients,
    topDrivers,
    rSquared: round(r2, 4),
    mae: round(mae),
    baseline: { strategy: "predict_global_mean", mae: round(naiveMae) },
    modelImprovementOverBaselinePct: naiveMae ? round(((naiveMae - mae) / naiveMae) * 100) : null,
  };
}

/* ------------------------- processItem dispatcher ------------------------- */

export async function processItem(input: string, params: any = {}): Promise<any> {
  const action = (params.action || "query") as string;
  const timestamp = new Date().toISOString();
  try {
    switch (action) {
      case "query":
        return { status: "completed", input, result: await query(params.filters || {}, params.limit || 25, params.offset || 0), timestamp };
      case "stats":
        return { status: "completed", input, result: await stats(params.fields), timestamp };
      case "sentiment_trends":
        return { status: "completed", input, result: await sentimentTrends(), timestamp };
      case "feature_level":
        return { status: "completed", input, result: await featureLevelAnalysis(), timestamp };
      case "fake_reviews":
        return { status: "completed", input, result: await fakeReviewDetection(), timestamp };
      case "competitor_comparison":
        return { status: "completed", input, result: await competitorComparison(params), timestamp };
      case "rating_prediction":
        return { status: "completed", input, result: await ratingPrediction(), timestamp };
      default:
        return { status: "error", input, error: `Unknown action: ${action}`, timestamp };
    }
  } catch (e) {
    return { status: "error", input, error: String(e), timestamp };
  }
}