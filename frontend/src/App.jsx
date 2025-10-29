import { useState, useRef } from 'react'
import './App.css'

function App() {
  const [query, setQuery] = useState('')
  const [response, setResponse] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])

  const BACKEND_URL = 'http://localhost:8000'

  // Handle text query
  const handleAskQuery = async () => {
    if (!query.trim()) return
    
    setIsLoading(true)
    try {
      const res = await fetch(`${BACKEND_URL}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      })
      const data = await res.json()
      setResponse(data.response)
      
      // Automatically convert response to speech
      await speakResponse(data.response)
    } catch (error) {
      setResponse(`Error: ${error.message}`)
    } finally {
      setIsLoading(false)
    }
  }

  // Speak the response using text-to-speech
  const speakResponse = async (text) => {
    if (!text || !text.trim()) return
    
    try {
      const res = await fetch(`${BACKEND_URL}/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text }),
      })
      const blob = await res.blob()
      const audioUrl = URL.createObjectURL(blob)
      const audio = new Audio(audioUrl)
      audio.play()
    } catch (error) {
      console.error('Error speaking response:', error)
    }
  }

  // Start recording
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      
      // Try to use WAV format if available, otherwise use webm
      let mimeType = 'audio/webm'
      if (MediaRecorder.isTypeSupported('audio/webm')) {
        mimeType = 'audio/webm'
      } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
        mimeType = 'audio/mp4'
      }
      
      const mediaRecorder = new MediaRecorder(stream, { mimeType })
      mediaRecorderRef.current = mediaRecorder
      chunksRef.current = []

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data)
        }
      }

      mediaRecorder.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: mimeType })
        console.log('Audio blob created:', blob.size, 'bytes, type:', mimeType)
        await transcribeAndProcess(blob, mimeType)
      }

      mediaRecorder.start()
      setIsRecording(true)
      console.log('Recording started with mimeType:', mimeType)
    } catch (error) {
      console.error('Error starting recording:', error)
      setResponse('Error: Could not access microphone. Please check permissions.')
    }
  }

  // Stop recording
  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop()
      mediaRecorderRef.current.stream.getTracks().forEach(track => track.stop())
      setIsRecording(false)
    }
  }

  // Transcribe audio and place in input, then process
  const transcribeAndProcess = async (audioBlob, mimeType = 'audio/webm') => {
    setIsLoading(true)
    try {
      // Step 1: Transcribe the audio
      const formData = new FormData()
      // Determine file extension based on mime type
      let filename = 'recording.webm'
      if (mimeType.includes('wav')) {
        filename = 'recording.wav'
      } else if (mimeType.includes('mp4')) {
        filename = 'recording.mp4'
      }
      
      formData.append('audio', audioBlob, filename)
      console.log('Sending audio for transcription:', filename, audioBlob.size, 'bytes')

      const transcribeRes = await fetch(`${BACKEND_URL}/transcribe`, {
        method: 'POST',
        body: formData,
      })
      
      // Check if response is OK
      if (!transcribeRes.ok) {
        const errorText = await transcribeRes.text()
        console.error('Transcribe error:', errorText)
        setResponse(`Error transcribing audio: ${transcribeRes.status} - ${errorText}`)
        return
      }
      
      const transcribeData = await transcribeRes.json()
      const transcribedText = transcribeData.text || ''
      
      console.log('Transcribed text:', transcribedText)
      
      // Step 2: Place transcription in input field (always, even if empty)
      setQuery(transcribedText || '')
      
      // Step 3: Check if transcription was successful
      if (transcribedText && transcribedText.trim()) {
        // Small delay to show the transcription in the input
        await new Promise(resolve => setTimeout(resolve, 500))
        
        // Step 4: Automatically process the query with the transcribed text
        const askRes = await fetch(`${BACKEND_URL}/ask`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: transcribedText }),
        })
        
        if (!askRes.ok) {
          const errorText = await askRes.text()
          setResponse(`Error processing query: ${askRes.status} - ${errorText}`)
          return
        }
        
        const askData = await askRes.json()
        setResponse(askData.response)
        
        // Step 5: Automatically convert response to speech
        if (askData.response) {
          await speakResponse(askData.response)
        }
      } else {
        // Show error but keep the empty transcription visible in input
        setResponse('Error: Transcription returned empty text. Please check your microphone and try again. Make sure you speak clearly and the recording is long enough.')
      }
    } catch (error) {
      console.error('Error in transcribeAndProcess:', error)
      setResponse(`Error: ${error.message}. Please check your microphone permissions and try again.`)
    } finally {
      setIsLoading(false)
    }
  }


  // Handle Enter key for text query
  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleAskQuery()
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-2xl w-full max-w-4xl p-8">
        <h1 className="text-4xl font-bold text-gray-800 mb-2 text-center">AI Agent</h1>
        <p className="text-gray-600 text-center mb-8">Ask questions or use voice input</p>

        {/* Query Input */}
        <div className="mb-6">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder="Ask a question..."
            className="w-full p-4 border-2 border-gray-300 rounded-lg focus:outline-none focus:border-indigo-500 resize-none text-gray-800"
            rows={4}
          />
        </div>

        {/* Buttons Row */}
        <div className="flex gap-4 mb-6 items-center">
          <button
            onClick={handleAskQuery}
            disabled={isLoading || !query.trim()}
            className="px-6 py-3 bg-indigo-600 text-white rounded-lg font-semibold hover:bg-indigo-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors text-xl"
          >
            &gt;
          </button>

          <button
            onClick={isRecording ? stopRecording : startRecording}
            disabled={isLoading}
            className={`px-6 py-3 rounded-lg font-semibold transition-colors flex items-center justify-center ${
              isRecording 
                ? 'bg-red-600 hover:bg-red-700 text-white' 
                : 'bg-green-600 hover:bg-green-700 text-white'
            }`}
          >
            {isRecording ? (
              <span className="flex items-center gap-2">
                <span className="w-3 h-3 bg-white rounded-full animate-pulse"></span>
                Stop Recording
              </span>
            ) : (
              <span className="flex items-center gap-2">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor">
                  <path fillRule="evenodd" d="M7 4a3 3 0 016 0v4a3 3 0 11-6 0V4zm4 10.93A7.001 7.001 0 0017 8a1 1 0 10-2 0A5 5 0 015 8a1 1 0 00-2 0 7.001 7.001 0 006 6.93V17H6a1 1 0 100 2h8a1 1 0 100-2h-3v-2.07z" clipRule="evenodd" />
                </svg>
              </span>
            )}
          </button>
        </div>


        {/* Response Display */}
        {(response || isLoading) && (
          <div className="p-6 bg-gray-50 rounded-lg border-2 border-gray-200">
            {isLoading ? (
              <div className="flex items-center justify-center py-8">
                <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-indigo-600"></div>
                <p className="ml-4 text-gray-600">Processing...</p>
              </div>
            ) : (
              <>
                <p className="text-sm text-gray-600 font-semibold mb-2">Response:</p>
                <p className="text-gray-800 whitespace-pre-wrap">{response}</p>
              </>
            )}
          </div>
        )}

        {/* Clear Button */}
        {(query || response) && (
          <button
            onClick={() => {
              setQuery('')
              setResponse('')
            }}
            className="mt-6 w-full px-4 py-2 bg-gray-200 text-gray-800 rounded-lg font-semibold hover:bg-gray-300 transition-colors"
          >
            Clear All
          </button>
        )}
      </div>
    </div>
  )
}

export default App
