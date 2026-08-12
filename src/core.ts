import * as fs from 'fs';
import * as path from 'path';

interface Review {
  id: string;
  product_name: string;
  category: string;
  rating: number;
  review_title: string;
  review_text: string;
  user_id: string;
  verified_purchase: boolean;
  helpful_votes: number;
  total_votes: number;
  review_date: string;
  price: number;
  brand: string;
  product_id: string;
}

let dataset: Review[] = [];

function loadDataset(): Review[] {
  if (dataset.length === 0) {
    const dataPath = path.join(__dirname, '..', 'data', 'dataset.json');
    dataset = JSON.parse(fs.readFileSync(dataPath, 'utf-8'));
  }
  return dataset;
}

export async function processItem(input: string, params: any = {}): Promise<any> {
  const data = loadDataset();
  const query = (input || '').toLowerCase();

  if (params.action === 'stats') {
    const total = data.length;
    const avgRating = +(data.reduce((s, r) => s + r.rating, 0) / total).toFixed(2);
    const avgPrice = +(data.reduce((s, r) => s + r.price, 0) / total).toFixed(2);
    const verifiedPct = +((data.filter((r) => r.verified_purchase).length / total) * 100).toFixed(1);
    const ratingDist: Record<number, number> = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
    const categoryCounts: Record<string, number> = {};
    const brandCounts: Record<string, number> = {};
    for (const r of data) {
      ratingDist[r.rating]++;
      categoryCounts[r.category] = (categoryCounts[r.category] || 0) + 1;
      brandCounts[r.brand] = (brandCounts[r.brand] || 0) + 1;
    }
    const topBrands = Object.entries(brandCounts).sort((a, b) => b[1] - a[1]).slice(0, 10);
    const topCategories = Object.entries(categoryCounts).sort((a, b) => b[1] - a[1]).slice(0, 10);
    return {
      status: 'completed',
      input,
      result: { totalReviews: total, averageRating: avgRating, averagePrice: avgPrice, verifiedPurchasePercent: verifiedPct, ratingDistribution: ratingDist, topBrands, topCategories },
      timestamp: new Date().toISOString(),
    };
  }

  if (params.action === 'search') {
    const keyword = query;
    const matches = data.filter(
      (r) =>
        r.product_name.toLowerCase().includes(keyword) ||
        r.review_text.toLowerCase().includes(keyword) ||
        r.brand.toLowerCase().includes(keyword)
    );
    return {
      status: 'completed',
      input,
      result: { count: matches.length, reviews: matches.slice(0, params.limit || 50) },
      timestamp: new Date().toISOString(),
    };
  }

  if (params.action === 'byProduct') {
    const productName = input;
    const matches = data.filter((r) => r.product_name.toLowerCase().includes(productName.toLowerCase()));
    const avgRating = matches.length > 0 ? +(matches.reduce((s, r) => s + r.rating, 0) / matches.length).toFixed(2) : 0;
    return {
      status: 'completed',
      input,
      result: { product: productName, totalReviews: matches.length, averageRating: avgRating, reviews: matches.slice(0, params.limit || 20) },
      timestamp: new Date().toISOString(),
    };
  }

  if (params.action === 'byCategory') {
    const category = input;
    const matches = data.filter((r) => r.category.toLowerCase().includes(category.toLowerCase()));
    const avgRating = matches.length > 0 ? +(matches.reduce((s, r) => s + r.rating, 0) / matches.length).toFixed(2) : 0;
    const avgPrice = matches.length > 0 ? +(matches.reduce((s, r) => s + r.price, 0) / matches.length).toFixed(2) : 0;
    return {
      status: 'completed',
      input,
      result: { category, totalReviews: matches.length, averageRating: avgRating, averagePrice: avgPrice },
      timestamp: new Date().toISOString(),
    };
  }

  const filtered = data.filter(
    (r) =>
      r.id.toLowerCase().includes(query) ||
      r.product_name.toLowerCase().includes(query) ||
      r.user_id.toLowerCase().includes(query)
  );
  return {
    status: 'completed',
    input,
    result: { count: filtered.length, reviews: filtered.slice(0, params.limit || 20) },
    timestamp: new Date().toISOString(),
  };
}