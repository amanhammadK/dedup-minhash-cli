import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import {
  ListToolsRequestSchema, CallToolRequestSchema,
  type ListToolsResult, type CallToolResult,
} from "@modelcontextprotocol/sdk/types.js";
import {
  query, getRecord, stats,
  sentimentTrends, featureLevelAnalysis, fakeReviewDetection,
  competitorComparison, ratingPrediction, processItem,
} from "./core.js";

export const server = new Server(
  { name: "e-commerce-product-reviews-2m", version: "2.0.0" },
  { capabilities: { tools: {} } }
);

const text = (r: any): CallToolResult => ({ content: [{ type: "text", text: JSON.stringify(r, null, 2) }] });
const call = async (fn: () => Promise<any>): Promise<CallToolResult> => text(await fn());

server.setRequestHandler(ListToolsRequestSchema, async (): Promise<ListToolsResult> => ({
  tools: [
    {
      name: "query_dataset",
      description: "Filter review records by field equality and paginate",
      inputSchema: {
        type: "object",
        properties: {
          filters: { type: "object", description: "e.g. { category: \"Electronics\" }" },
          limit: { type: "number", default: 25 },
          offset: { type: "number", default: 0 },
        },
      },
    },
    {
      name: "get_record",
      description: "Fetch a single record by id field",
      inputSchema: {
        type: "object",
        properties: { idValue: { type: "string" }, idField: { type: "string", default: "id" } },
        required: ["idValue"],
      },
    },
    {
      name: "get_stats",
      description: "Summary statistics for numeric and categorical fields",
      inputSchema: { type: "object", properties: { fields: { type: "array", items: { type: "string" } } } },
    },
    {
      name: "sentiment_trends",
      description: "Weekly sentiment trends, overall distribution, and per-category sentiment",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "feature_level_analysis",
      description: "Mentions and average rating per product feature; positive/negative drivers",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "fake_review_detection",
      description: "Flag duplicate text, unverified bursts, and suspicious patterns",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "competitor_comparison",
      description: "Compare brands or categories on rating, sentiment, verification, and helpfulness",
      inputSchema: {
        type: "object",
        properties: { groupBy: { type: "string", description: "brand or category", default: "category" } },
      },
    },
    {
      name: "rating_prediction",
      description: "Linear regression predicting rating from verified, text length, helpfulness, and price",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "process_item",
      description: "Generic dispatcher: params.action = sentiment_trends|feature_level|fake_reviews|competitor_comparison|rating_prediction|query|stats",
      inputSchema: {
        type: "object",
        properties: { input: { type: "string" }, params: { type: "object" } },
      },
    },
  ],
}));

server.setRequestHandler(CallToolRequestSchema, async (request): Promise<CallToolResult> => {
  const { name, arguments: args } = request.params;
  switch (name) {
    case "query_dataset":
      return call(() => query((args?.filters as any) || {}, (args?.limit as number) || 25, (args?.offset as number) || 0));
    case "get_record":
      return call(() => getRecord(args?.idValue as string, (args?.idField as string) || "id"));
    case "get_stats":
      return call(() => stats(args?.fields as string[]));
    case "sentiment_trends":
      return call(() => sentimentTrends());
    case "feature_level_analysis":
      return call(() => featureLevelAnalysis());
    case "fake_review_detection":
      return call(() => fakeReviewDetection());
    case "competitor_comparison":
      return call(() => competitorComparison({ groupBy: (args?.groupBy as string) || "category" }));
    case "rating_prediction":
      return call(() => ratingPrediction());
    case "process_item":
      return call(() => processItem((args?.input as string) || "", (args?.params as any) || {}));
    default:
      throw new Error("Unknown tool");
  }
});