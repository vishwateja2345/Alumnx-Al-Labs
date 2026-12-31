FROM node:22-alpine AS web
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY frontend ./frontend
RUN npx vite build frontend --config frontend/vite.config.ts
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY data ./data
COPY --from=web /app/frontend/dist ./frontend/dist
EXPOSE 8000
# Render injects PORT. Access logs disabled so query strings cannot leak credentials.
CMD ["sh","-c","exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
