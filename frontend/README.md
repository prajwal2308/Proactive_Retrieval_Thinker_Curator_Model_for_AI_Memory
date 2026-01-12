# Thinker-Curator Frontend

A React-based frontend for the Thinker-Curator Proactive Memory System. This application demonstrates the negotiation process between two agents (Thinker and Curator) to decide which memories to store, discard, or summarize.

## Features

- **Interactive Demo**: Input text and watch the agents negotiate a decision.
- **Memory Store**: Browse stored memories with pagination and filtering.
- **Evaluation**: Visualize model performance metrics (F1, npDCG).
- **Settings**: Configure agent weights and API connection.

## Tech Stack

- **Framework**: React 18 + Vite
- **Language**: TypeScript
- **Styling**: TailwindCSS
- **Routing**: React Router v6
- **Charts**: Recharts
- **Icons**: Lucide React
- **Testing**: Vitest + React Testing Library

## Prerequisites

- Node.js 18+
- npm or yarn
- Backend service running (default: http://localhost:8001)

## Getting Started

1. **Install dependencies**
   ```bash
   npm install
   ```

2. **Configure Environment**
   Copy `.env.example` to `.env` (optional, defaults are provided):
   ```bash
   cp .env.example .env
   ```
   
   Default API URL is `http://localhost:8001/api`. To change it:
   ```
   VITE_API_BASE_URL=http://your-backend-url:8000/api
   ```

3. **Run Development Server**
   ```bash
   npm run dev
   ```
   Open http://localhost:5173 to view the app.

## Docker Setup

To run the frontend in a container:

```bash
# Build the image
docker build -t thinker-curator-frontend .

# Run the container
docker run -p 3000:80 -e VITE_API_BASE_URL=http://host.docker.internal:8001/api thinker-curator-frontend
```

Or use Docker Compose with the backend:

```bash
docker-compose -f docker-compose.yml -f docker-compose.frontend.yml up
```

## Testing

Run unit tests:
```bash
npm test
```

Run smoke test (requires backend running):
```bash
./scripts/manual_smoke_test.sh
```

## Project Structure

- `src/components`: Reusable UI components
- `src/pages`: Main application pages
- `src/services`: API client and types
- `src/lib`: Utilities
