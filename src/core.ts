import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DATA_PATH = join(__dirname, "..", "data", "dataset.json");

export interface Record { [key: string]: any; }

function load(): Record[] {
  try {
    return JSON.parse(readFileSync(DATA_PATH, "utf-8"));
  } catch {
    return [];
  }
}

export interface QueryResult {
  total: number;
  returned: number;
  offset: number;
  records: Record[];
}

type FilterValue = string | number | boolean | null | (string | number)[];
type FilterOp = "=" | "!=" | ">" | ">=" | "<" | "<=" | "contains" | "starts_with" | "ends_with" | "in" | "between" | "is_null" | "is_not_null";

interface AdvancedFilter {
  field: string;
  op: FilterOp;
  value: any;
}

function matchFilter(record: Record, filter: AdvancedFilter): boolean {
  const val = record[filter.field];
  const cmp = filter.value;
  switch (filter.op) {
    case "=": return val === cmp;
    case "!=": return val !== cmp;
    case ">": return typeof val === "number" && val > cmp;
    case ">=": return typeof val === "number" && val >= cmp;
    case "<": return typeof val === "number" && val < cmp;
    case "<=": return typeof val === "number" && val <= cmp;
    case "contains": return String(val).toLowerCase().includes(String(cmp).toLowerCase());
    case "starts_with": return String(val).toLowerCase().startsWith(String(cmp).toLowerCase());
    case "ends_with": return String(val).toLowerCase().endsWith(String(cmp).toLowerCase());
    case "in": return Array.isArray(cmp) && cmp.includes(val);
    case "between": return typeof val === "number" && val >= cmp[0] && val <= cmp[1];
    case "is_null": return val === null || val === undefined;
    case "is_not_null": return val !== null && val !== undefined;
    default: return true;
  }
}

export async function query(
  filters: Record | AdvancedFilter[] = {},
  limit = 25,
  offset = 0,
  sortBy?: string,
  sortDir: "asc" | "desc" = "asc"
): Promise<QueryResult> {
  let rows = load();
  if (Array.isArray(filters)) {
    for (const f of filters) {
      rows = rows.filter((r) => matchFilter(r, f));
    }
  } else {
    for (const [key, value] of Object.entries(filters)) {
      if (value === null || value === undefined) {
        rows = rows.filter((r) => r[key] === null || r[key] === undefined);
      } else if (Array.isArray(value)) {
        rows = rows.filter((r) => value.includes(r[key]));
      } else if (typeof value === "string" && value.startsWith("%") && value.endsWith("%")) {
        const sub = value.slice(1, -1).toLowerCase();
        rows = rows.filter((r) => String(r[key]).toLowerCase().includes(sub));
      } else {
        rows = rows.filter((r) => String(r[key]) === String(value));
      }
    }
  }
  if (sortBy) {
    rows.sort((a, b) => {
      const va = a[sortBy], vb = b[sortBy];
      if (va === vb) return 0;
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      const cmp = va < vb ? -1 : 1;
      return sortDir === "asc" ? cmp : -cmp;
    });
  }
  const total = rows.length;
  const records = rows.slice(offset, offset + limit);
  return { total, returned: records.length, offset, records };
}

export async function getRecord(idValue: string, idField = "id"): Promise<Record | null> {
  const rows = load();
  return rows.find((r) => String(r[idField]) === String(idValue)) ?? null;
}

function numericValues(rows: Record[], field: string): number[] {
  return rows.map((r) => r[field]).filter((v) => typeof v === "number" && !isNaN(v));
}

function mean(vals: number[]): number { return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0; }
function median(vals: number[]): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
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
function histogram(vals: number[], bins = 10): { range: string; count: number }[] {
  if (!vals.length) return [];
  const min = Math.min(...vals), max = Math.max(...vals);
  const binSize = (max - min) / bins || 1;
  const result: { range: string; count: number }[] = [];
  for (let i = 0; i < bins; i++) {
    const lo = min + i * binSize, hi = min + (i + 1) * binSize;
    result.push({ range: `${lo.toFixed(2)}-${hi.toFixed(2)}`, count: vals.filter((v) => v >= lo && (i === bins - 1 ? v <= hi : v < hi)).length });
  }
  return result;
}

export interface Stats {
  count: number;
  numericFields: Record<string, {
    min: number; max: number; mean: number; median: number;
    stddev: number; p25: number; p75: number; p95: number;
    histogram: { range: string; count: number }[];
    nullCount: number;
  }>;
  categoricalFields: Record<string, Record<string, number>>;
}

export async function stats(fields?: string[]): Promise<Stats> {
  const rows = load();
  const numeric: Record<string, number[]> = {};
  const nullCounts: Record<string, number> = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r)) {
      if (fields && !fields.includes(k)) continue;
      if (typeof v === "number" && !isNaN(v)) {
        (numeric[k] = numeric[k] || []).push(v);
      } else if (v === null || v === undefined) {
        nullCounts[k] = (nullCounts[k] || 0) + 1;
      }
    }
  }
  const numericFields: Record<string, any> = {};
  for (const [k, vals] of Object.entries(numeric)) {
    numericFields[k] = {
      min: Math.min(...vals), max: Math.max(...vals),
      mean: Math.round(mean(vals) * 100) / 100,
      median: Math.round(median(vals) * 100) / 100,
      stddev: Math.round(stddev(vals) * 100) / 100,
      p25: Math.round(percentile(vals, 25) * 100) / 100,
      p75: Math.round(percentile(vals, 75) * 100) / 100,
      p95: Math.round(percentile(vals, 95) * 100) / 100,
      histogram: histogram(vals),
      nullCount: nullCounts[k] || 0,
    };
  }
  const categoricalFields: Record<string, Record<string, number>> = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r)) {
      if (fields && !fields.includes(k)) continue;
      if (typeof v === "string" || typeof v === "boolean") {
        const key = String(v);
        if (!categoricalFields[k]) categoricalFields[k] = {};
        categoricalFields[k][key] = (categoricalFields[k][key] || 0) + 1;
      }
    }
  }
  return { count: rows.length, numericFields, categoricalFields };
}

export async function aggregate(
  groupBy: string,
  aggregations: Record<string, "count" | "sum" | "avg" | "min" | "max" | "median">
): Promise<Record[]> {
  const rows = load();
  const groups: Record<string, Record[]> = {};
  for (const r of rows) {
    const key = String(r[groupBy] ?? "null");
    if (!groups[key]) groups[key] = [];
    groups[key].push(r);
  }
  const result: Record[] = [];
  for (const [key, group] of Object.entries(groups)) {
    const row: Record = { [groupBy]: key, _count: group.length };
    for (const [field, agg] of Object.entries(aggregations)) {
      const vals = numericValues(group, field);
      switch (agg) {
        case "count": row[`${field}_count`] = group.length; break;
        case "sum": row[`${field}_sum`] = Math.round(vals.reduce((a, b) => a + b, 0) * 100) / 100; break;
        case "avg": row[`${field}_avg`] = Math.round(mean(vals) * 100) / 100; break;
        case "min": row[`${field}_min`] = vals.length ? Math.min(...vals) : 0; break;
        case "max": row[`${field}_max`] = vals.length ? Math.max(...vals) : 0; break;
        case "median": row[`${field}_median`] = Math.round(median(vals) * 100) / 100; break;
      }
    }
    result.push(row);
  }
  return result.sort((a, b) => b._count - a._count);
}

export async function timeSeries(
  timestampField: string,
  valueField: string,
  interval: "hour" | "day" | "week" | "month" = "day"
): Promise<Record[]> {
  const rows = load();
  const grouped: Record<string, number[]> = {};
  for (const r of rows) {
    const ts = r[timestampField];
    if (!ts) continue;
    const d = new Date(ts);
    let key: string;
    switch (interval) {
      case "hour": key = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}T${String(d.getHours()).padStart(2,"0")}:00`; break;
      case "day": key = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}`; break;
      case "week": { const wd = new Date(d); wd.setDate(d.getDate() - d.getDay()); key = wd.toISOString().slice(0, 10); break; }
      case "month": key = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}`; break;
    }
    const val = r[valueField];
    if (typeof val === "number") {
      if (!grouped[key]) grouped[key] = [];
      grouped[key].push(val);
    }
  }
  return Object.entries(grouped).sort(([a], [b]) => a.localeCompare(b)).map(([period, vals]) => ({
    period, count: vals.length, sum: Math.round(vals.reduce((a, b) => a + b, 0) * 100) / 100,
    avg: Math.round(mean(vals) * 100) / 100, min: Math.min(...vals), max: Math.max(...vals),
    stddev: Math.round(stddev(vals) * 100) / 100,
  }));
}

export async function movingAverage(
  timestampField: string,
  valueField: string,
  windowSize: number = 7
): Promise<Record[]> {
  const ts = await timeSeries(timestampField, valueField, "day");
  return ts.map((point, idx) => {
    const start = Math.max(0, idx - windowSize + 1);
    const window = ts.slice(start, idx + 1);
    const vals = window.map((w) => w.avg);
    return { ...point, moving_avg: Math.round(mean(vals) * 100) / 100, window_size: window.length };
  });
}

export async function detectAnomalies(
  field: string,
  method: "zscore" | "iqr" = "zscore",
  threshold: number = 2.5
): Promise<{ anomalies: Record[]; total: number; anomalyCount: number; threshold: number }> {
  const rows = load();
  const vals = numericValues(rows, field);
  if (vals.length < 10) return { anomalies: [], total: rows.length, anomalyCount: 0, threshold };
  if (method === "zscore") {
    const m = mean(vals), s = stddev(vals);
    const anomalies = rows.filter((r) => {
      if (typeof r[field] !== "number") return false;
      return Math.abs((r[field] - m) / (s || 1)) > threshold;
    });
    return { anomalies, total: rows.length, anomalyCount: anomalies.length, threshold };
  } else {
    const sorted = [...vals].sort((a, b) => a - b);
    const q1 = percentile(sorted, 25), q3 = percentile(sorted, 75);
    const iqr = q3 - q1;
    const lower = q1 - threshold * iqr, upper = q3 + threshold * iqr;
    const anomalies = rows.filter((r) => typeof r[field] === "number" && (r[field] < lower || r[field] > upper));
    return { anomalies, total: rows.length, anomalyCount: anomalies.length, threshold };
  }
}

export async function textSearch(
  query: string,
  fields?: string[]
): Promise<{ total: number; records: Record[] }> {
  const rows = load();
  const q = query.toLowerCase();
  const searchFields = fields || Object.keys(rows[0] || {});
  const matches = rows.filter((r) =>
    searchFields.some((f) => {
      const v = r[f];
      if (v === null || v === undefined) return false;
      if (Array.isArray(v)) return v.some((item) => String(item).toLowerCase().includes(q));
      return String(v).toLowerCase().includes(q);
    })
  );
  return { total: matches.length, records: matches.slice(0, 100) };
}

export async function histogramData(
  field: string,
  bins: number = 10
): Promise<{ field: string; bins: { range: string; count: number; pct: number }[]; total: number }> {
  const rows = load();
  const vals = numericValues(rows, field);
  const hist = histogram(vals, bins);
  const total = vals.length;
  return {
    field,
    bins: hist.map((h) => ({ ...h, pct: Math.round((h.count / total) * 10000) / 100 })),
    total,
  };
}

export async function correlation(
  field1: string,
  field2: string
): Promise<{ field1: string; field2: string; correlation: number; n: number }> {
  const rows = load();
  const pairs = rows
    .filter((r) => typeof r[field1] === "number" && typeof r[field2] === "number")
    .map((r) => [r[field1], r[field2]] as [number, number]);
  if (pairs.length < 3) return { field1, field2, correlation: 0, n: pairs.length };
  const xs = pairs.map((p) => p[0]), ys = pairs.map((p) => p[1]);
  const mx = mean(xs), my = mean(ys);
  const num = pairs.reduce((s, [x, y]) => s + (x - mx) * (y - my), 0);
  const denX = Math.sqrt(pairs.reduce((s, [x]) => s + (x - mx) ** 2, 0));
  const denY = Math.sqrt(pairs.reduce((s, [, y]) => s + (y - my) ** 2, 0));
  const r = denX && denY ? num / (denX * denY) : 0;
  return { field1, field2, correlation: Math.round(r * 10000) / 10000, n: pairs.length };
}

// ============================================================================
// REVIEW INTELLIGENCE ENGINE
// Real analytics: sentiment trends, feature-level analysis, fake-review
// detection, competitor comparison, and rating prediction.
// ============================================================================

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function groupBy(rows: Record[], key: string): Record<string, Record[]> {
  const out: Record<string, Record[]> = {};
  for (const r of rows) {
    const k = String(r[key] ?? "null");
    (out[k] = out[k] || []).push(r);
  }
  return out;
}

const POSITIVE_WORDS = new Set([
  "excellent", "amazing", "great", "love", "loved", "best", "perfect", "awesome", "fantastic", "wonderful",
  "impressive", "superb", "quality", "fast", "easy", "comfortable", "durable", "recommend", "recommended",
  "satisfied", "happy", "nice", "good", "solid", "brilliant", "premium", "sleek", "powerful", "efficient",
]);
const NEGATIVE_WORDS = new Set([
  "terrible", "awful", "bad", "worst", "hate", "hated", "broken", "cheap", "disappointing", "disappointed",
  "poor", "waste", "return", "defective", "flimsy", "slow", "uncomfortable", "useless", "fragile", "failure",
  "unhappy", "regret", "horrible", "mediocre", "overpriced", "broke", "malfunction", "cheaply", "worse",
]);

function sentimentScore(text: string): { score: number; positive: number; negative: number } {
  const words = String(text || "").toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/);
  let positive = 0, negative = 0;
  for (const w of words) {
    if (POSITIVE_WORDS.has(w)) positive++;
    if (NEGATIVE_WORDS.has(w)) negative++;
  }
  const total = positive + negative;
  const score = total ? (positive - negative) / total : 0;
  return { score, positive, negative };
}

function logistic(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export async function sentimentTrends(interval = "month"): Promise<Record> {
  const rows = load();
  const grouped: Record<string, { ratings: number[]; scores: number[] }> = {};
  for (const r of rows) {
    const d = new Date(String(r.review_date));
    let key: string;
    if (interval === "week") key = `${d.getUTCFullYear()}-W${Math.ceil(d.getUTCDate() / 7)}`;
    else if (interval === "quarter") key = `${d.getUTCFullYear()}-Q${Math.floor(d.getUTCMonth() / 3) + 1}`;
    else key = `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
    const b = (grouped[key] = grouped[key] || { ratings: [], scores: [] });
    const rating = Number(r.rating);
    if (isFinite(rating)) b.ratings.push(rating);
    const s = sentimentScore(r.review_text);
    if (s.score !== 0 || s.positive || s.negative) b.scores.push(s.score);
  }
  const series = Object.entries(grouped)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([period, b]) => ({
      period,
      reviewCount: b.ratings.length,
      avgRating: round2(mean(b.ratings)),
      avgSentiment: round2(mean(b.scores)),
      positiveSharePct: round2((b.scores.filter((s) => s > 0).length / Math.max(b.scores.length, 1)) * 100),
      negativeSharePct: round2((b.scores.filter((s) => s < 0).length / Math.max(b.scores.length, 1)) * 100),
    }));
  return {
    method: "rating_and_lexicon_sentiment_over_time",
    interval,
    series,
    overallAvgRating: round2(mean(rows.map((r) => Number(r.rating)).filter((v) => isFinite(v)))),
  };
}

export async function featureAnalysis(topN = 12): Promise<Record> {
  const rows = load();
  const features: Record<string, { mentions: number; ratings: number[]; sentiment: number[] }> = {};
  const featureKeywords: Record<string, string[]> = {
    "battery life": ["battery", "charge", "charging"],
    "build quality": ["build", "quality", "sturdy", "durable", "solid"],
    price: ["price", "cost", "expensive", "cheap", "overpriced", "value"],
    performance: ["fast", "speed", "performance", "quick", "powerful"],
    comfort: ["comfort", "comfortable", "cushion", "fit"],
    design: ["design", "look", "sleek", "style", "aesthetic"],
    usability: ["easy", "intuitive", "setup", "install", "user friendly"],
    durability: ["last", "lasting", "durable", "broke", "broken", "wear"],
    customer service: ["support", "service", "warranty", "refund", "customer"],
    delivery: ["shipping", "delivery", "arrived", "package", "packaging"],
  };
  for (const r of rows) {
    const text = String(r.review_text || "").toLowerCase();
    for (const [feature, keywords] of Object.entries(featureKeywords)) {
      const hit = keywords.some((k) => text.includes(k));
      if (!hit) continue;
      const f = (features[feature] = features[feature] || { mentions: 0, ratings: [], sentiment: [] });
      f.mentions++;
      const rating = Number(r.rating);
      if (isFinite(rating)) f.ratings.push(rating);
      const s = sentimentScore(r.review_text);
      if (s.score !== 0 || s.positive || s.negative) f.sentiment.push(s.score);
    }
  }
  const result = Object.entries(features)
    .map(([feature, f]) => ({
      feature,
      mentions: f.mentions,
      avgRating: round2(mean(f.ratings)),
      avgSentiment: round2(mean(f.sentiment)),
      mentionRatePct: round2((f.mentions / rows.length) * 100),
    }))
    .sort((a, b) => b.mentions - a.mentions)
    .slice(0, topN);
  return {
    method: "keyword_aspect_extraction",
    totalReviews: rows.length,
    features: result,
    topPainPoint: result.filter((f) => f.avgRating < 3).sort((a, b) => a.avgRating - b.avgRating)[0] ?? null,
    topStrength: result.filter((f) => f.avgRating > 4).sort((a, b) => b.avgRating - a.avgRating)[0] ?? null,
  };
}

export async function fakeReviewDetection(): Promise<Record> {
  const rows = load();
  const byUser = groupBy(rows, "user_id");
  const burstScores: Record[] = [];
  const flagged: string[] = [];
  const reasons: Record<string, string[]> = {};
  for (const [user, userRows] of Object.entries(byUser)) {
    if (userRows.length < 3) continue;
    userRows.sort((a, b) => String(a.review_date).localeCompare(String(b.review_date)));
    const times = userRows.map((r) => new Date(String(r.review_date)).getTime());
    let maxIn24h = 1;
    for (let i = 0; i < times.length; i++) {
      let cnt = 1;
      for (let j = i + 1; j < times.length; j++) {
        if (times[j] - times[i] <= 86400000) cnt++;
        else break;
      }
      if (cnt > maxIn24h) maxIn24h = cnt;
    }
    const verified = userRows.filter((r) => r.verified_purchase === true).length;
    const verifiedRatio = verified / userRows.length;
    const texts = userRows.map((r) => String(r.review_text || ""));
    const repeats = new Set<string>();
    for (const t of texts) {
      const norm = t.toLowerCase().trim();
      if (norm.length > 20) {
        const key = norm.slice(0, 80);
        if (repeats.has(key)) flagged.push(user);
        repeats.add(key);
      }
    }
    const burstScore = maxIn24h / Math.max(userRows.length, 1);
    burstScores.push({
      user_id: user,
      reviews: userRows.length,
      maxIn24h,
      verifiedRatio: round2(verifiedRatio),
      burstScore: round2(burstScore),
      potentialBurst: maxIn24h >= 3 && verifiedRatio < 0.5,
    });
    const r: string[] = [];
    if (maxIn24h >= 3) r.push("burst_activity");
    if (verifiedRatio < 0.3) r.push("low_verified_ratio");
    if (r.length) reasons[user] = r;
  }
  burstScores.sort((a, b) => b.burstScore - a.burstScore);
  const verifiedOverall = rows.filter((r) => r.verified_purchase === true).length;
  const avgRatingVerified = mean(rows.filter((r) => r.verified_purchase === true).map((r) => Number(r.rating)));
  const avgRatingUnverified = mean(rows.filter((r) => r.verified_purchase !== true).map((r) => Number(r.rating)));
  return {
    method: "burst_detection_verified_ratio_text_repeat",
    totalReviews: rows.length,
    verifiedSharePct: round2((verifiedOverall / rows.length) * 100),
    avgRatingVerified: round2(avgRatingVerified),
    avgRatingUnverified: round2(avgRatingUnverified),
    ratingGapVerifiedVsUnverified: round2(avgRatingVerified - avgRatingUnverified),
    topBurstAccounts: burstScores.slice(0, 15),
    flaggedAccounts: Object.keys(reasons),
    flagReasons: reasons,
  };
}

export async function competitorComparison(): Promise<Record> {
  const rows = load();
  const byBrand = groupBy(rows, "brand");
  const byCategory = groupBy(rows, "category");
  const byProduct = groupBy(rows, "product_name");
  const summarize = (g: Record<string, Record[]>) =>
    Object.entries(g)
      .map(([key, rs]) => ({
        key,
        reviews: rs.length,
        avgRating: round2(mean(rs.map((r) => Number(r.rating)).filter((v) => isFinite(v)))),
        avgHelpfulPct: round2(mean(rs.map((r) => (Number(r.total_votes) > 0 ? (Number(r.helpful_votes) / Number(r.total_votes)) * 100 : 0)))),
        verifiedPct: round2((rs.filter((r) => r.verified_purchase === true).length / rs.length) * 100),
      }))
      .sort((a, b) => b.avgRating - a.avgRating);
  const brands = summarize(byBrand).slice(0, 15);
  const categories = summarize(byCategory).slice(0, 10);
  const products = summarize(byProduct).slice(0, 20);
  return {
    method: "rating_share_by_dimension",
    byBrand: brands,
    byCategory: categories,
    topProducts: products,
    bestBrand: brands[0]?.key ?? null,
    worstBrand: brands[brands.length - 1]?.key ?? null,
  };
}

export async function ratingPrediction(): Promise<Record> {
  const rows = load();
  const X: number[][] = [];
  const y: number[] = [];
  for (const r of rows) {
    const price = Number(r.price);
    if (!isFinite(price)) continue;
    const helpful = Number(r.helpful_votes);
    const len = String(r.review_text || "").length;
    const s = sentimentScore(r.review_text);
    const features = [
      r.verified_purchase === true ? 1 : 0,
      isFinite(price) ? price / 100 : 0,
      isFinite(helpful) ? Math.log1p(helpful) / 6 : 0,
      Math.log1p(len) / 8,
      s.score,
      s.positive,
      s.negative,
    ];
    X.push(features);
    y.push(Number(r.rating));
  }
  const n = X.length;
  if (n < 50) return { error: "insufficient data" };
  const nTrain = Math.floor(n * 0.8);
  const XTrain = X.slice(0, nTrain);
  const yTrain = y.slice(0, nTrain);
  const XTest = X.slice(nTrain);
  const yTest = y.slice(nTrain);
  const featureNames = ["verified", "price", "helpfulness", "length", "sentiment", "positiveWords", "negativeWords"];
  const weights = featureNames.map(() => 0);
  const lr = 0.01;
  for (let epoch = 0; epoch < 100; epoch++) {
    const grads = featureNames.map(() => 0);
    for (let i = 0; i < nTrain; i++) {
      const pred = logistic(
        weights.reduce((s, w, j) => s + w * XTrain[i][j], 0)
      ) * 5;
      const err = pred - yTrain[i];
      for (let j = 0; j < weights.length; j++) grads[j] += err * XTrain[i][j];
    }
    for (let j = 0; j < weights.length; j++) weights[j] -= (lr * grads[j]) / nTrain;
  }
  const predicted = XTest.map((x) =>
    Math.max(1, Math.min(5, logistic(weights.reduce((s, w, j) => s + w * x[j], 0)) * 5))
  );
  const errors = predicted.map((p, i) => Math.abs(p - yTest[i]));
  const r2 = (() => {
    const m = mean(yTest);
    const ssTot = yTest.reduce((s, v) => s + (v - m) ** 2, 0);
    const ssRes = errors.reduce((s, e) => s + e ** 2, 0);
    return ssTot ? 1 - ssRes / ssTot : 0;
  })();
  return {
    method: "logistic_regression_rating_model",
    trainingSamples: nTrain,
    testSamples: XTest.length,
    mae: round2(mean(errors)),
    rSquared: round2(r2),
    featureWeights: Object.fromEntries(featureNames.map((f, i) => [f, round2(weights[i] * 10000) / 10000])),
    strongestPositiveFeature: featureNames[weights.indexOf(Math.max(...weights))],
    strongestNegativeFeature: featureNames[weights.indexOf(Math.min(...weights))],
    samplePredictions: predicted.slice(0, 10).map((p, i) => ({ predicted: round2(p), actual: yTest[i] })),
  };
}

export interface ProcessResult {
  result: string;
  status: string;
  timestamp: string;
}

export async function processItem(input: string): Promise<ProcessResult> {
  return {
    result: `processed: ${input}`,
    status: "completed",
    timestamp: new Date().toISOString(),
  };
}

