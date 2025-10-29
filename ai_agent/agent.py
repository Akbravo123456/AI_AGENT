import logging
import os
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.memory import ConversationBufferWindowMemory
from sentence_transformers import SentenceTransformer
import sentence_transformers.util as util
import torch
from functools import lru_cache
from dotenv import load_dotenv
import inspect
import aiohttp
import wikipediaapi
import asyncio

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class Agent:
    gemini_key=os.getenv("GEMINI_API_KEY")
    def __init__(self,memory_size:int=5):
        if not self.gemini_key:
            raise ValueError("GOOGLE_API_KEY is not set in env variables")

        self.llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0.5,google_api_key=self.gemini_key)
        self.memory=ConversationBufferWindowMemory(k=memory_size,return_messages=True)
        self.weather_api=os.getenv("OPENWEATHER_API")
        self.news_api=os.getenv("NEWS_API")
        self.elevenlabs_api=os.getenv("ELEVENLABS_API")
        self.voice=os.getenv("VOICE")

        self.transformer_model=SentenceTransformer("all-MiniLM-L6-v2")
        self.tool_registry=self._discover_tools()
        
        # Add examples for tools to improve semantic routing
        self.tool_registry["weather"]["examples"] = [
            "what is weather of thane",
            "weather in New York",
            "temperature in Paris",
            "forecast for London",
            "what's the weather like in Mumbai",
            "climate in Tokyo",
            "weather conditions in Delhi",
            "how hot is it in Mumbai",
            "weather forecast",
            "temperature today"
        ]
        self.tool_registry["wikipedia"]["examples"] = [
            "tell me about Python",
            "what is artificial intelligence",
            "information about Einstein",
            "Wikipedia article on the Eiffel Tower",
            "explain machine learning",
            "who is Shakespeare",
            "details about the solar system",
            "information on",
            "tell me about",
            "what is"
        ]
        self.tool_registry["news"]["examples"] = [
            "news about technology",
            "latest news on artificial intelligence",
            "news about artificial intelligence",
            "summary of latest news about artificial intelligence",
            "current events about climate change",
            "recent news about sports",
            "headlines about politics",
            "news on science",
            "latest updates about SpaceX",
            "what's happening in",
            "latest news",
            "recent headlines",
            "what are the latest news",
            "get me news about",
            "what's the news on",
            "latest developments in",
            "current news",
            "breaking news about",
            "recent developments"
        ]

        self.corpus,self.intent_index=self._build_router_corpus()
        self.intent_embs=self.transformer_model.encode(self.corpus,normalize_embeddings=True)

    async def query_processing(self,query:str):
        try:
            logging.info(f"Processing the query:{query}")
            self.memory.save_context({"input":query},{"output":""})

            needs_api,context_type,extracted_data=self._decide_routing(query)

            if needs_api:
                logging.info(f"Routing to API: {context_type} with data: {extracted_data}")
                external_context=await self._dispatch_tool(context_type,extracted_data,query)
                logging.info(f"API response received (length: {len(str(external_context))} chars): {str(external_context)[:200]}...")
                
                # Validate API response
                if not external_context or external_context.strip() == "":
                    logging.warning(f"API returned empty response for {context_type}")
                    external_context = f"API call to {context_type} returned no data"
                
                # Verify API actually returned data (not an error)
                context_str = str(external_context)
                is_valid_api_data = (
                    "real-time" in context_str.lower() or 
                    "REAL-TIME" in context_str or
                    ("latest news" in context_str.lower() and "error" not in context_str.lower() and "could not" not in context_str.lower()) or
                    (context_type == "weather" and (
                        "forecast for" in context_str.lower() or 
                        "current weather in" in context_str.lower() or
                        "weather in" in context_str.lower()
                    ) and "error" not in context_str.lower() and "could not" not in context_str.lower() and "°C" in context_str) or
                    ("wikipedia:" in context_str.lower() and context_type == "wikipedia" and "error" not in context_str.lower())
                )
                
                # Check for explicit error indicators
                has_error = (
                    "error" in context_str.lower() or
                    "could not" in context_str.lower() or
                    "not configured" in context_str.lower() or
                    "status:" in context_str.lower() or
                    "failed" in context_str.lower()
                )
                
                if has_error:
                    is_valid_api_data = False
                    logging.error(f"❌ {context_type} API returned error: {context_str[:150]}")
                
                if not is_valid_api_data and context_type == "news":
                    logging.warning(f"⚠️  News API response doesn't look like valid data: {context_str[:100]}")
                elif not is_valid_api_data and context_type == "weather":
                    logging.error(f"❌ Weather API response doesn't look like valid data: {context_str[:100]}")
                    logging.error(f"   Full response: {context_str}")
                    # Try to understand why - check if it's actually valid weather data
                    if "°C" in context_str or "temperature" in context_str.lower() or "humidity" in context_str.lower():
                        # It might actually be valid but our check is too strict
                        if ("current weather" in context_str.lower() or "forecast" in context_str.lower() or "weather in" in context_str.lower()):
                            is_valid_api_data = True
                            logging.info("   ✅ Re-evaluated: Response is valid (contains weather data)")
                elif not is_valid_api_data and context_type == "wikipedia":
                    logging.warning(f"⚠️  Wikipedia API response doesn't look like valid data: {context_str[:100]}")
                
                reason=f"Selected {context_type} via semantic routing combined with LLM."
                logging.info(f"Generating LLM response with API context from {context_type} (valid: {is_valid_api_data})")
                response=await self._generate_with_context(query,external_context)
                
                # Final check - if LLM response still says no real-time access, but we have API data, prepend a note
                if is_valid_api_data and ("don't have access" in response.lower() or "do not have" in response.lower() or "up to my training" in response.lower()):
                    logging.error(f"LLM ignored API data! Response contains denial of real-time access. Prepending correction.")
                    response = f"[NOTE: I have access to real-time data via API. Here's the current information:]\n\n{response}"
                
                logging.info(f"Generated response (length: {len(response)} chars)")
                self.memory.save_context({"input":query},{"output":response})
                return reason,response
            else:
                logging.info("No API routing needed - using LLM directly")
                reason="Query can be answered directly using LLM knowledge and conversation history."
                response=await self._generate_with_memory(query)
                self.memory.save_context({"input":query},{"output":response})
                return reason,response

        except Exception as e:
            logging.error(f"Error processing query:{str(e)}",exc_info=True)
            return f"Error:{str(e)}","Encountered an error.Please Try again."

    async def speech_to_text(self,audio:bytes,content_type:str="audio/wav"):
        if not self.elevenlabs_api:
            raise ValueError("ELEVENLABS_API is not set")
        url="https://api.elevenlabs.io/v1/speech-to-text"
        headers={
            "xi-api-key":self.elevenlabs_api
        }
        data=aiohttp.FormData()
        data.add_field("model_id", "scribe_v1")
        
        # Determine filename and content type based on input
        filename = "audio.wav"
        if "webm" in content_type.lower():
            filename = "audio.webm"
            content_type = "audio/webm"
        elif "mp4" in content_type.lower() or "m4a" in content_type.lower():
            filename = "audio.mp4"
            content_type = "audio/mp4"
        else:
            content_type = "audio/wav"
        
        data.add_field("file",audio,filename=filename,content_type=content_type)
        logging.info(f"🎤 Sending audio to ElevenLabs: {filename}, {len(audio)} bytes, type: {content_type}")
        async with aiohttp.ClientSession() as session:
            async with session.post(url,headers=headers,data=data) as r:
                if r.status !=200:
                    text=await r.text()
                    error_msg = f"ElevenLabs error: {r.status} {text}"
                    logging.error(error_msg)
                    raise RuntimeError(error_msg)
                payload=await r.json()
                text_result = payload.get("text", "")
                if not text_result:
                    logging.warning("⚠️  ElevenLabs returned empty text")
                else:
                    logging.info(f"✅ Transcription successful: {text_result[:50]}...")
                return text_result

    async def text_to_speech(self,text:str):
        if not self.elevenlabs_api:
            raise ValueError("ELEVENLABS_API is not set")
        voice_id=self.voice
        url=f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers={
            "Accept":"audio/mpeg",
            "Content-Type":"application/json",
            "xi-api-key": self.elevenlabs_api
        }
        body={
            "text":text,
            "model_id":"eleven_multilingual_v2",
            "voice_settings":{"stability": 0.5,"similarity_boost":0.75}
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url,headers=headers,json=body) as r:
                if r.status !=200:
                    err=await r.text()
                    raise RuntimeError(f"ElevenLabs TTS error:{r.status} {err}")
                return await r.read()

    def _discover_tools(self):
        registry={}
        for name,fn in inspect.getmembers(self,predicate=inspect.ismethod):
            if name.startswith("tool_"):
                tool=name.replace("tool_","")
                registry[tool]={"fn":fn,"description":(fn.__doc__ or tool).strip(),"examples": getattr(fn,"examples",[]),"extractor": getattr(fn, "extractor", None)}
        return registry

    def _build_router_corpus(self):
        corpus,names=[],[]
        for tool,meta in self.tool_registry.items():
            corpus.append(meta["description"])
            names.append(tool)
            for ex in meta["examples"]:
                corpus.append(ex)
                names.append(tool)
        return corpus,names

    def _decide_routing(self,query:str):
        """
        Use sentence transformer semantic matching as PRIMARY method to route queries to APIs.
        Keyword-based routing is only used as fallback for low-confidence semantic matches.
        """
        if not self.corpus or not query.strip():
            return False,"",None
        
        logging.info(f"🔍 Starting intent detection for query: '{query}'")
        
        # PRIMARY: Use sentence transformer for semantic intent matching
        q_embedding = self.transformer_model.encode(query, normalize_embeddings=True)
        sims = util.cos_sim(q_embedding, self.intent_embs)[0]
        
        # Get top 3 matches for analysis
        top_k = min(3, len(sims))
        top_values, top_indices = torch.topk(sims, top_k)
        top_matches = [(self.intent_index[int(idx.item())], float(val.item())) for val, idx in zip(top_values, top_indices)]
        
        # Best match
        idx = int(sims.argmax().item())
        score = float(sims[idx].item())
        tool = self.intent_index[idx]
        
        THRESHOLD = 0.25  # Threshold for semantic matching
        
        logging.info(f"📊 Semantic similarity scores:")
        for i, (tool_name, tool_score) in enumerate(top_matches, 1):
            logging.info(f"   {i}. {tool_name}: {tool_score:.3f}")
        logging.info(f"✅ Best match: '{tool}' with semantic similarity score: {score:.3f} (threshold: {THRESHOLD})")
        
        # Check for queries that should go directly to LLM (general knowledge/historical facts)
        query_lower = query.lower().strip()
        
        # General knowledge question patterns - these don't need APIs, LLM can answer
        general_knowledge_patterns = [
            r"who (invented|discovered|created|founded|designed|built|wrote|painted|composed|developed)",
            r"when (was|did|were|is)",
            r"what (is|are) (the|a|an) (history|origin|invention|discovery|meaning)",
            r"where (was|is|did)",
        ]
        
        is_general_knowledge = any(re.search(pattern, query_lower) for pattern in general_knowledge_patterns)
        
        if is_general_knowledge:
            logging.info(f"📚 Detected general knowledge question, routing directly to LLM (no API needed)")
            return False, "", None
        
        # Decision logic: Use semantic score as primary indicator
        # Use higher threshold for Wikipedia (0.40) since LLM can handle most questions
        # Use medium threshold for news (0.35) and weather (0.30)
        if tool == "wikipedia":
            WIKI_THRESHOLD = 0.40  # Higher threshold for Wikipedia
            if score >= WIKI_THRESHOLD:
                logging.info(f"🎯 High confidence Wikipedia match ({score:.3f} >= {WIKI_THRESHOLD}), routing to 'wikipedia' API")
                extractor = self.tool_registry[tool]["extractor"]
                params = extractor(query) if callable(extractor) else self._default_extract(tool, query)
                logging.info(f"📝 Extracted parameters for 'wikipedia': {params}")
                return True, tool, params
            else:
                logging.info(f"📚 Low Wikipedia confidence ({score:.3f} < {WIKI_THRESHOLD}), LLM can likely answer directly")
                return False, "", None
        elif tool == "news":
            NEWS_THRESHOLD = 0.35
            if score >= NEWS_THRESHOLD:
                logging.info(f"🎯 High confidence news match ({score:.3f} >= {NEWS_THRESHOLD}), routing to 'news' API")
                extractor = self.tool_registry[tool]["extractor"]
                params = extractor(query) if callable(extractor) else self._default_extract(tool, query)
                logging.info(f"📝 Extracted parameters for 'news': {params}")
                return True, tool, params
        elif tool == "weather":
            WEATHER_THRESHOLD = 0.30
            if score >= WEATHER_THRESHOLD:
                logging.info(f"🎯 High confidence weather match ({score:.3f} >= {WEATHER_THRESHOLD}), routing to 'weather' API")
                extractor = self.tool_registry[tool]["extractor"]
                params = extractor(query) if callable(extractor) else self._default_extract(tool, query)
                logging.info(f"📝 Extracted parameters for 'weather': {params}")
                return True, tool, params
        
        # For other tools or low scores, use keyword fallback
        if score >= THRESHOLD:
            # High confidence - use semantic match
            logging.info(f"🎯 High confidence semantic match ({score:.3f} >= {THRESHOLD}), routing to '{tool}' API")
            extractor = self.tool_registry[tool]["extractor"]
            params = extractor(query) if callable(extractor) else self._default_extract(tool, query)
            logging.info(f"📝 Extracted parameters for '{tool}': {params}")
            return True, tool, params
        else:
            # Low confidence - use keyword fallback (only for specific patterns)
            logging.info(f"⚠️  Low semantic confidence ({score:.3f} < {THRESHOLD}), checking keyword-based fallback")
            
            # More specific keyword patterns
            # News: must explicitly mention current/recent news
            if "latest news" in query_lower or "recent news" in query_lower or "current news" in query_lower or "breaking news" in query_lower or ("news" in query_lower and ("about" in query_lower or "on" in query_lower)):
                if "news" in self.tool_registry:
                    logging.info(f"🔑 Keyword fallback: routing to 'news' API")
                    params = self._default_extract("news", query)
                    return True, "news", params
            
            # Weather: explicit weather keywords
            if any(kw in query_lower for kw in ["weather", "temperature", "forecast", "climate"]):
                if "weather" in self.tool_registry:
                    logging.info(f"🔑 Keyword fallback: routing to 'weather' API")
                    params = self._default_extract("weather", query)
                    return True, "weather", params
            
            # Wikipedia: only for explicit requests or "tell me about" with clear topic
            # Skip "who is/was" patterns as they're usually general knowledge
            if ("tell me about" in query_lower and len(query.split()) > 4) or \
               ("what is" in query_lower and len(query.split()) > 3) or \
               ("information about" in query_lower) or \
               ("explain" in query_lower and "wikipedia" in query_lower):
                if "wikipedia" in self.tool_registry:
                    logging.info(f"🔑 Keyword fallback: routing to 'wikipedia' API")
                    params = self._default_extract("wikipedia", query)
                    return True, "wikipedia", params
            
            # No confident match found
            logging.info(f"❌ No confident match found, routing to LLM directly (no API call)")
            return False, "", None

    def _default_extract(self,tool:str,query:str):
        if tool=="weather":
            return {"city":self._extract_city(query)}
        if tool=="wikipedia":
            return {"entity":self._extract_entity(query)}
        if tool=="news":
            return {"topic":self._extract_topic(query)}
        return {}

    async def _dispatch_tool(self, tool, params, query):
        if tool in self.tool_registry:
            return await self.tool_registry[tool]['fn'](**params)
        return f"Tool {tool} not found."

    async def tool_weather(self,city:str):
        """Get current weather forecast for a city. Handles weather queries, temperature, forecast, climate conditions."""
        if not self.weather_api:
            logging.error("❌ Weather API not configured - OPENWEATHER_API environment variable not set")
            return "Weather API not configured"
        
        logging.info(f"🌤️  WEATHER API CALL: Fetching weather for city: '{city}'")
        logging.info(f"📡 API Key present: {bool(self.weather_api)} (length: {len(self.weather_api) if self.weather_api else 0})")
        # Use HTTPS and current/weather endpoint for current weather, or forecast endpoint
        # Try current weather first as it's simpler and faster
        url="https://api.openweathermap.org/data/2.5/weather"
        params={
            "appid": self.weather_api,
            "units": "metric"
        }
        is_numeric_id = city.isdigit()
        if is_numeric_id:
            params["id"]=city
            logging.info(f"🌐 Using city ID: {city}")
        else:
            params["q"]=city
            logging.info(f"🌐 Using city name: {city}")

        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(url,params=params) as r:
                    if r.status != 200:
                        err_text = await r.text()
                        logging.error(f"❌ Weather API error: {r.status} - {err_text}")
                        logging.error(f"   URL: {url}")
                        logging.error(f"   Params: appid=***, q={city}, units=metric")
                        # For 404 or other errors, try forecast endpoint as fallback
                        if r.status == 404:
                            logging.warning(f"🔄 404 error for city '{city}' - Retrying with forecast endpoint...")
                            try:
                                forecast_result = await self._try_forecast_endpoint(city)
                                logging.info(f"✅ Forecast endpoint fallback succeeded")
                                return forecast_result
                            except Exception as fallback_err:
                                logging.error(f"❌ Forecast fallback also failed: {str(fallback_err)}")
                                return f"Could not fetch weather for {city} (Status: {r.status}). API Error: {err_text[:100]}"
                        # For other errors, still try forecast as fallback
                        logging.info(f"🔄 Non-404 error ({r.status}) - Attempting forecast endpoint fallback...")
                        try:
                            forecast_result = await self._try_forecast_endpoint(city)
                            logging.info(f"✅ Forecast endpoint fallback succeeded")
                            return forecast_result
                        except Exception as fallback_err:
                            logging.error(f"❌ Forecast fallback failed: {str(fallback_err)}")
                            return f"Could not fetch weather for {city} (Status: {r.status}). Error: {err_text[:100]}"
                    
                    data = await r.json()
                    
                    # Check for API errors in response
                    if data.get("cod") != "200" and data.get("cod") != 200:
                        error_msg = data.get("message", "Unknown error")
                        logging.error(f"❌ Weather API returned error: {error_msg}")
                        # Try forecast endpoint as fallback
                        logging.info(f"🔄 Retrying with forecast endpoint...")
                        return await self._try_forecast_endpoint(city)
                    
                    # Current weather endpoint response format
                    main = data.get("main", {})
                    weather_list = data.get("weather", [])
                    weather = weather_list[0] if weather_list else {}
                    temp = main.get("temp")
                    feels_like = main.get("feels_like")
                    desc = weather.get("description", "unknown conditions")
                    humidity = main.get("humidity")
                    location = data.get("name", city)
                    country = data.get("sys", {}).get("country", "")
                    wind = data.get("wind", {})
                    wind_speed = wind.get("speed", "N/A")
                    
                    result = f"Current weather in {location}{', ' + country if country else ''}: {temp}°C (feels like {feels_like}°C), {desc}, {humidity}% humidity, wind {wind_speed} m/s"
                    logging.info(f"✅ Weather API SUCCESS: Retrieved current weather for {location}")
                    logging.info(f"   Temperature: {temp}°C, Conditions: {desc}, Humidity: {humidity}%")
                    return result
        except Exception as e:
            logging.error(f"❌ Exception fetching weather: {str(e)}", exc_info=True)
            # Try forecast endpoint as fallback
            logging.info(f"🔄 Exception occurred - Attempting fallback to forecast endpoint...")
            try:
                return await self._try_forecast_endpoint(city)
            except Exception as fallback_error:
                logging.error(f"❌ Fallback also failed: {str(fallback_error)}")
                return f"Error fetching weather for '{city}': {str(e)}"
    
    async def _try_forecast_endpoint(self, city: str):
        """Fallback method to try forecast endpoint if current weather fails"""
        try:
            url = "https://api.openweathermap.org/data/2.5/forecast"
            params = {
                "appid": self.weather_api,
                "units": "metric"
            }
            is_numeric_id = city.isdigit()
            if is_numeric_id:
                params["id"] = city
            else:
                params["q"] = city
            
            logging.info(f"🌐 Trying forecast endpoint for: {city}")
            async with aiohttp.ClientSession() as s:
                async with s.get(url, params=params) as r:
                    if r.status != 200:
                        err_text = await r.text()
                        logging.error(f"❌ Forecast endpoint also failed: {r.status} - {err_text}")
                        return f"Could not fetch weather for {city} (Status: {r.status})"
                    
                    data = await r.json()
                    
                    if data.get("cod") != "200" and data.get("cod") != 200:
                        error_msg = data.get("message", "Unknown error")
                        logging.error(f"❌ Forecast API returned error: {error_msg}")
                        return f"Could not fetch weather for {city}: {error_msg}"

                    if not data.get("list"):
                        logging.warning(f"⚠️  No forecast data in response for city: {city}")
                        return f"No forecast data available for {city}"

                    first = data["list"][0]
                    main = first.get("main", {})
                    weather = (first.get("weather") or [{}])[0]
                    temp = main.get("temp")
                    desc = weather.get("description", "unknown conditions")
                    humidity = main.get("humidity")
                    when = first.get("dt_txt", "")
                    location = data.get("city", {}).get("name") or city
                    
                    result = f"Forecast for {location} at {when}: {temp}°C, {desc}, {humidity}% humidity"
                    logging.info(f"✅ Forecast endpoint SUCCESS: Retrieved forecast for {location}")
                    return result
        except Exception as e:
            logging.error(f"❌ Forecast endpoint also failed: {str(e)}", exc_info=True)
            return f"Error fetching weather for '{city}': {str(e)}"

    async def tool_wikipedia(self,entity:str):
        """Search Wikipedia for information about a topic, person, place, or concept. Provides detailed encyclopedia articles."""
        wiki=wikipediaapi.Wikipedia(language="en",extract_format=wikipediaapi.ExtractFormat.WIKI)
        title=entity.strip().replace("_", " ")
        page=wiki.page(title)

        if not page.exists():
            tokens=[t for t in title.split() if t.isalpha()]
            if tokens:
                candidate=" ".join(tokens[-2:]).title()
                page=wiki.page(candidate)

        if not page.exists():
            return f"No Wikipedia info for {entity}"

        summary=page.summary or page.text
        if not summary:
            return f"No Wikipedia info for {entity}"

        max_chars=800
        if len(summary)>max_chars:
            summary=summary[:max_chars].rsplit(".", 1)[0] + "."
        return f"Wikipedia: {summary}"

    async def tool_news(self,topic:str):
        """Get latest news articles about any topic. Fetches recent news, current events, headlines, and breaking news. Use this for queries asking about news, latest updates, current events, or what's happening."""
        if not self.news_api:
            logging.error("❌ News API not configured - NEWS_API environment variable not set")
            return "News API not configured"
        
        logging.info(f"📰 NEWS API CALL: Fetching news for topic: '{topic}'")
        logging.info(f"📡 API Key present: {bool(self.news_api)} (length: {len(self.news_api) if self.news_api else 0})")
        url="https://newsdata.io/api/1/news"
        # Remove 'page' parameter if it's causing issues, or use category/q parameters properly
        params={"apikey":self.news_api,"q":topic,"language":"en"}
        logging.info(f"🌐 Making HTTP request to: {url} with topic: {topic}")

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url,params=params) as r:
                    if r.status !=200:
                        err=await r.text()
                        logging.error(f"News API error: {r.status} - {err}")
                        return f"Could not fetch news for '{topic}': {r.status} {err}"
                    
                    data=await r.json()
                    results=data.get("results") or []
                    logging.info(f"✅ News API SUCCESS: Returned {len(results)} results")
                    if results:
                        logging.info(f"   First result title: {results[0].get('title', 'N/A')[:50]}...")
                    
                    if not results:
                        logging.warning(f"No news results found for topic: {topic}")
                        return f"No recent news found for '{topic}'. Try a different search term."

                    max_items=5  # Increased from 3 to 5 for better coverage
                    lines=[]
                    for i, item in enumerate(results[:max_items], 1):
                        title=item.get("title", "No title")
                        source=item.get("source_id", "Unknown source")
                        date=item.get("pubDate", "Unknown date")
                        description = item.get("description", "")
                        # Format as clear real-time news items
                        if description:
                            lines.append(f"{i}. {title}\n   Description: {description}\n   Published: {date} | Source: {source}")
                        else:
                            lines.append(f"{i}. {title}\n   Published: {date} | Source: {source}")

                    summary="\n\n".join(lines)
                    logging.info(f"Successfully fetched news for topic: {topic}")
                    # Format response to clearly indicate this is REAL-TIME data
                    return f"""REAL-TIME NEWS DATA (fetched from live API):
Topic: {topic}
Timestamp: Current/Live

{summary}

NOTE: This data was retrieved from a live news API and represents current, up-to-date information."""
        except Exception as e:
            logging.error(f"Error fetching news: {str(e)}", exc_info=True)
            return f"Error fetching news for '{topic}': {str(e)}"

    async def _generate_with_context(self,query:str,context:str):
        # Check if context indicates API was called but returned no results or errors
        context_lower = context.lower()
        is_error = (
            "not configured" in context_lower or 
            "error" in context_lower or 
            "could not fetch" in context_lower or 
            "could not" in context_lower or
            "no recent news found" in context_lower or
            "status:" in context_lower or
            "failed" in context_lower
        )
        
        if is_error:
            logging.warning(f"⚠️  API returned error/empty result: {context[:100]}")
            prompt=f"""User Query: {query}

The external API was called but encountered an issue: {context}

Please respond to the user query helpfully. Since the API couldn't provide real-time data, you can:
1. Use your general knowledge if relevant
2. Acknowledge that the API call failed
3. Suggest the user check a weather website or app directly
4. Be helpful and clear about the limitation

Provide a helpful response:"""
        else:
            # API returned data - MUST use it
            prompt=f"""You have been provided with real-time data from an API. Use this data to answer the user's query.

API DATA (REAL-TIME):
{context}

User Query: {query}

Instructions:
1. The data above is current, real-time information from an API
2. Use this data as your primary source to answer the query
3. Present the information naturally and conversationally
4. Reference the sources/dates when available
5. DO NOT say you don't have access to real-time information - you DO via the API data above
6. If the data is about weather, present it clearly with temperature, conditions, and other details

Provide a helpful response using the API data:"""
        
        logging.info(f"Generating response with context length: {len(context)} chars")
        logging.info(f"Context preview: {context[:300]}...")
        loop=asyncio.get_event_loop()
        resp=await loop.run_in_executor(None,self.llm.invoke,[HumanMessage(content=prompt)])
        logging.info(f"LLM response preview: {resp.content[:200]}...")
        return resp.content

    async def _generate_with_memory(self, query: str) -> str:
        hist=self.memory.chat_memory.messages[-6:]
        htxt="\n".join(("User" if isinstance(m, HumanMessage) else "Assistant")+f": {m.content}" for m in hist)
        prompt=f"Previous conversation:\n{htxt}\n\nCurrent query: {query}\n\nProvide a helpful answer." if htxt else f"Query: {query}\n\nProvide a helpful answer."
        loop=asyncio.get_event_loop()
        resp=await loop.run_in_executor(None, self.llm.invoke,[HumanMessage(content=prompt)])
        return resp.content

    def _extract_city(self,query:str):
        q=query.lower()
        # Time qualifiers to remove (these shouldn't be part of city names)
        time_qualifiers = ["today", "now", "right now", "currently", "this moment", "at the moment"]
        
        # Try different patterns to extract city name
        patterns = [
            ("weather in ", "in "),
            ("weather of ", "of "),
            ("weather at ", "at "),
            ("weather for ", "for "),
            ("temperature in ", "in "),
            ("forecast for ", "for "),
            ("in ", "in "),
            ("of ", "of "),
        ]
        
        for pattern, key in patterns:
            if pattern in q:
                i = q.find(pattern)
                city_part = query[i+len(pattern):].strip()
                
                # Remove time qualifiers from the end
                for qualifier in time_qualifiers:
                    city_part = city_part.replace(f" {qualifier}", "").replace(f", {qualifier}", "").replace(qualifier + ".", "").replace(qualifier + "?", "").replace(qualifier + "!", "")
                
                # Take first 1-3 words (city names can be multi-word like "New York")
                words = city_part.split()
                # Filter out time-related words
                filtered_words = [w for w in words[:3] if w.lower() not in time_qualifiers and not w.lower() in ["today", "tomorrow", "now"]]
                if filtered_words:
                    city = " ".join(filtered_words).rstrip(".,!?")
                    if city:
                        return city
                # Fallback: take words even if some time qualifiers slipped through
                words = city_part.split()[:3]
                city = " ".join(words).rstrip(".,!?")
                # Clean up any remaining time qualifiers
                for qualifier in time_qualifiers:
                    city = city.replace(qualifier, "").strip()
                if city:
                    return city.rstrip(".,!?")
        
        # If no pattern found, try to extract last 1-2 words as city name
        words = query.strip().split()
        # Remove time qualifiers
        filtered_words = [w for w in words if w.lower() not in time_qualifiers]
        if len(filtered_words) >= 1:
            return " ".join(filtered_words[-2:]).rstrip(".,!?")
        return query.strip().rstrip(".,!?") if query.strip() else "London"

    def _extract_entity(self,query:str):
        qc=query.rstrip("?!,.")
        q_lower = qc.lower()
        
        # Remove common query prefixes
        prefixes = [
            "tell me about ", "what is ", "what's ", "who is ", "who was ",
            "information about ", "details about ", "explain ", "describe ",
            "information on ", "tell me ", "what are ", "explain about ",
            "wiki ", "wikipedia ", "search for ", "find information about "
        ]
        
        for prefix in prefixes:
            if q_lower.startswith(prefix):
                entity = qc[len(prefix):].strip()
                # Take up to 5 words for entity name
                words = entity.split()[:5]
                return " ".join(words).rstrip("?!,.")
        
        # If no prefix, take the last few words
        words = qc.split()
        if len(words) >= 2:
            return " ".join(words[-3:])  # Take last 3 words instead of 2
        return qc

    def _extract_topic(self,query:str):
        q=query.lower()
        prefixes = [
            "news about ", "news on ", "latest news about ", "recent news about ",
            "what's happening in ", "headlines about ", "current events about ",
            "latest news on ", "recent news on ", "news ", "headlines ",
            "latest updates about ", "recent updates about "
        ]
        
        for prefix in prefixes:
            if prefix in q:
                i = q.find(prefix)
                topic = query[i + len(prefix):].rstrip("?!,.").strip()
                # Take up to 4 words for topic
                words = topic.split()[:4]
                return " ".join(words) if words else "technology"
        
        # If no prefix found, try to extract from query
        words = q.split()
        if "news" in words or "headlines" in words or "latest" in words:
            # Try to get words after these keywords
            for i, word in enumerate(words):
                if word in ["news", "headlines", "latest", "recent"] and i + 1 < len(words):
                    return " ".join(words[i+1:min(i+5, len(words))])
        
        return "technology"