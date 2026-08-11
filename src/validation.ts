import { z } from "zod";
import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DATA_PATH = join(__dirname, "..", "data", "dataset.json");

export const ProductReviewSchema = z.object({
  id: z.string(),
  product_name: z.string(),
  category: z.string(),
  rating: z.number().int().min(1).max(5),
  review_title: z.string(),
  review_text: z.string(),
  user_id: z.string(),
  verified_purchase: z.boolean(),
  helpful_votes: z.number().int().min(0),
  total_votes: z.number().int().min(0),
  review_date: z.string(),
  price: z.number().min(0),
  brand: z.string(),
  product_id: z.string(),
});

export const DatasetSchema = z.array(ProductReviewSchema);
export type ProductReview = z.infer<typeof ProductReviewSchema>;

export function loadAndValidate(): { valid: ProductReview[]; errors: z.ZodError[] } {
  const raw = JSON.parse(readFileSync(DATA_PATH, "utf-8"));
  const valid: ProductReview[] = [];
  const errors: z.ZodError[] = [];
  for (const item of raw) {
    const result = ProductReviewSchema.safeParse(item);
    if (result.success) {
      valid.push(result.data);
    } else {
      errors.push(result.error);
    }
  }
  return { valid, errors };
}

export function validateRecord(record: unknown): record is ProductReview {
  return ProductReviewSchema.safeParse(record).success;
}
