# AI Agent Frontend

A modern React + Vite + Tailwind CSS frontend for the AI Agent backend.

## Features

- **Text Query**: Ask questions directly to the AI agent
- **Voice Query**: Record your voice and get AI responses
- **Text to Speech**: Convert text responses to speech
- **Transcribe**: Convert speech to text
- **Smart Routing**: The backend intelligently routes queries to weather, news, or Wikipedia APIs

## Getting Started

### Prerequisites

- Node.js 18+ installed
- Backend server running on `http://localhost:8000`

### Installation

```bash
# Install dependencies
npm install

# Start development server
npm run dev
```

### Build for Production

```bash
npm run build
```

## Backend API Endpoints

The frontend connects to the following backend endpoints:

- `POST /ask` - Send text queries
- `POST /ask-speech` - Send voice queries  
- `POST /transcribe` - Transcribe audio to text
- `POST /speak` - Convert text to speech

## Tech Stack

- **React 19** - UI framework
- **Vite** - Build tool
- **Tailwind CSS v4** - Styling
- **MediaRecorder API** - Voice recording
