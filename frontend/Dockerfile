FROM node:20-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --registry=https://registry.yarnpkg.com --fetch-timeout=15000 --fetch-retries=1 --no-audit --no-fund

COPY tsconfig.json vite.config.ts index.html ./
COPY styles ./styles
COPY src ./src

RUN npx tsc --noEmit && npm run build

FROM nginx:alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
