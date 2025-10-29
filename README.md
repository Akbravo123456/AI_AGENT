# Evolusis AI Agent

An intelligent AI assistant with semantic intent routing, real-time API integration, and voice capabilities.

## Features

- **Semantic Intent Routing**: Uses sentence transformers for intent detection to automatically route queries to appropriate APIs (Weather, News, Wikipedia) or answers directly via LLM
- **LLM Integration**: Powered by Google Gemini Flash 2.5 model
- **Real-time API Integration**: 
  - Weather data via OpenWeatherMap
  - Latest news via Newsdata.io
  - Wikipedia search
- **Voice Interface**: Speech-to-text and text-to-speech using ElevenLabs
- **Conversational Memory**: Maintains context across conversations

## Project Structure

```
evolusis/
├── ai_agent/          # Backend FastAPI server
│   ├── agent.py       # Core AI agent with routing logic
│   ├── main.py        # FastAPI application
│   └── requirements.txt
└── frontend/          # React frontend
    └── src/
        └── App.jsx    # Main React component
```

## Setup

### Backend

1. Navigate to `ai_agent/` directory
2. Create virtual environment:
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate  # On Windows: myenv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create `.env` file in `ai_agent/` directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   OPENWEATHER_API=your_openweather_api_key
   NEWS_API=your_newsdata_api_key
   ELEVENLABS_API=your_elevenlabs_api_key
   VOICE=your_elevenlabs_voice_id
   ```
5. Start the server:
   ```bash
   uvicorn main:app --reload
   ```

### Frontend

1. Navigate to `frontend/` directory
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start development server:
   ```bash
   npm run dev
   ```

The frontend will be available at `http://localhost:5173` and backend at `http://localhost:8000`.

## API Endpoints

- `POST /ask` - Send text query
- `POST /ask-speech` - Send audio query (speech-to-text + query processing)
- `POST /transcribe` - Convert audio to text
- `POST /speak` - Convert text to speech

## How It Works

1. **Intent Detection**: Sentence transformers (`all-MiniLM-L6-v2`) analyze query semantics to detect intent
2. **Query Routing**: Routes queries based on semantic similarity:
   - General knowledge questions → LLM directly (Gemini Flash 2.5)
   - Weather queries → OpenWeatherMap API
   - News queries → Newsdata.io API
   - Wikipedia queries → Wikipedia API
3. **Response Generation**: Google Gemini Flash 2.5 generates responses using API data when available

## Technologies

- **Backend**: FastAPI, LangChain, Google Gemini Flash 2.5, Sentence Transformers (all-MiniLM-L6-v2)
- **Frontend**: React, Vite, TailwindCSS
- **APIs**: OpenWeatherMap, Newsdata.io, Wikipedia, ElevenLabs

