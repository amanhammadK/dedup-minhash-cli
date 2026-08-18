# e-commerce-product-reviews-2m

2,000 product reviews with ratings, text, and helpfulness votes

## Quick Start

```bash
npm install && python scripts/generate.py
cp .env.example .env
# Edit .env with your credentials
npm run dev
```


## Tools

- **query** — Query reviews by product, rating, or keyword
- **stats** — Get review statistics and sentiment distributions

## Docker

```bash
docker build -t e-commerce-product-reviews-2m .
docker run -p 8080:8080 --env-file .env e-commerce-product-reviews-2m
```

## Health Check

```bash
curl http://localhost:8080/health
```

## API

Connect via MCP protocol:
- **SSE endpoint:** `http://localhost:8080/sse`
- **Message endpoint:** `http://localhost:8080/message`

## License

MIT
