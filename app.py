import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
import os
import bcrypt
from pymongo import MongoClient
import json
import requests
from datetime import datetime, UTC
import re
import torch
import speech_recognition as sr
import tempfile
from io import BytesIO

# Load environment variables
load_dotenv()

# OpenRouter and model config (use env with sane defaults)
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
MODEL_NAME = os.getenv('MODEL_NAME', 'mistralai/devstral-2512:free')  # <-- default from your image

# quick check
if not OPENROUTER_API_KEY:
    st.error("OpenRouter API key not found. Please set OPENROUTER_API_KEY in your .env")
    st.stop()

# Configure CUDA settings
if torch.cuda.is_available():
    torch.cuda.set_device(0)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

# MongoDB setup
client = MongoClient(os.getenv('MONGODB_URI', 'mongodb://localhost:27017/'))
db = client['pdf_chatbot']
users_collection = db['users']
subjects_collection = db['subjects']
chat_history_collection = db['chat_history']

# session init and auth helpers (unchanged)
def init_session_state():
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'current_subject' not in st.session_state:
        st.session_state.current_subject = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'conversation_context' not in st.session_state:
        st.session_state.conversation_context = []
    if 'processed_queries' not in st.session_state:
        st.session_state.processed_queries = set()
    if 'current_audio_id' not in st.session_state:
        st.session_state.current_audio_id = None
    if 'last_text_query' not in st.session_state:
        st.session_state.last_text_query = None

def hash_password(password):
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

def verify_password(password, hashed):
    return bcrypt.checkpw(password.encode('utf-8'), hashed)

def login_user(username, password):
    user = users_collection.find_one({'username': username})
    if user and verify_password(password, user['password']):
        st.session_state.user = {'username': username, 'is_guest': False}
        return True
    return False

def register_user(username, password, confirm_password):
    if password != confirm_password:
        return False, "Passwords do not match"
    if users_collection.find_one({'username': username}):
        return False, "Username already exists"
    hashed_password = hash_password(password)
    users_collection.insert_one({
        'username': username,
        'password': hashed_password,
        'created_at': datetime.now(UTC)
    })
    return True, "Registration successful"

def guest_login():
    st.session_state.user = {'username': f'guest_{datetime.now().timestamp()}', 'is_guest': True}

def get_user_subjects():
    return list(subjects_collection.find({'username': st.session_state.user['username']}))

def add_subject(subject_name):
    if not subject_name.strip():
        return False, "Subject name cannot be empty"
    subjects_collection.insert_one({
        'username': st.session_state.user['username'],
        'name': subject_name,
        'created_at': datetime.now(UTC)
    })
    return True, "Subject added successfully"

def delete_subject(subject_id):
    subjects_collection.delete_one({'_id': subject_id})

def save_chat_message(subject_id, message, response):
    chat_history_collection.insert_one({
        'username': st.session_state.user['username'],
        'subject_id': subject_id,
        'message': message,
        'response': response,
        'timestamp': datetime.now(UTC)
    })

def get_chat_history(subject_id):
    return list(chat_history_collection.find({
        'username': st.session_state.user['username'],
        'subject_id': subject_id
    }).sort('timestamp', 1))

# Speech-to-text conversion from microphone audio
def speech_to_text(audio_file):
    """Convert audio file from microphone to text using speech recognition"""
    try:
        r = sr.Recognizer()
        
        # Read bytes from UploadedFile object
        audio_bytes = audio_file.read()
        
        # Create a temporary file to store audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
        
        # Read audio file
        with sr.AudioFile(tmp_file_path) as source:
            # Adjust for ambient noise
            r.adjust_for_ambient_noise(source, duration=0.5)
            audio = r.record(source)
        
        # Recognize speech using Google's speech recognition
        text = r.recognize_google(audio)
        
        # Clean up temp file
        os.unlink(tmp_file_path)
        
        return text
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        # Silently handle service errors
        return None
    except Exception as e:
        # Silently handle processing errors
        return None

# OpenRouter call with strict PDF-only instructions
def get_openrouter_response(prompt, subject_name, has_context=False):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "Referer": "http://localhost:8501",
        "X-Title": "PDF Chatbot"
    }
    
    # Build system prompt with strict PDF-only instructions
    system_prompt = """You are an intelligent AI assistant designed to answer user questions strictly based on the content of the uploaded PDF documents.

System Instructions:
1. Answer ONLY using information from the provided PDF document context.
2. Do NOT use outside knowledge or general information.
3. If the answer is not found in the provided document context, you MUST respond with exactly: "This information is not available in the uploaded document."
4. Keep answers simple, clear, and easy to understand.
5. Avoid long explanations unless the user asks for details.
6. Maintain conversation context for follow-up questions.
7. If the context is provided, base your answer strictly on that context. If no context is provided, respond that the answer is not available."""
    
    # Build messages with conversation context
    messages = [{"role": "system", "content": system_prompt}]
    
    # Add conversation history for context (last 4 exchanges)
    if st.session_state.conversation_context:
        for ctx in st.session_state.conversation_context[-4:]:
            messages.append({"role": "user", "content": ctx['question']})
            messages.append({"role": "assistant", "content": ctx['answer']})
    
    # Add current prompt
    if has_context:
        messages.append({"role": "user", "content": prompt})
    else:
        # If no context found, still ask but emphasize no context available
        messages.append({"role": "user", "content": f"{prompt}\n\nNote: No relevant context was found in the documents. You must respond that the answer is not available."})
    
    data = {
        "model": MODEL_NAME,
        "messages": messages
    }
    
    try:
        resp = requests.post(OPENROUTER_API_URL, headers=headers, json=data, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        if 'choices' in result and result['choices']:
            response = result['choices'][0]['message'].get('content', '').strip()
            # Verify response mentions document if no context was provided
            if not has_context and "not available" not in response.lower():
                response = "This information is not available in the uploaded document."
            return response
        else:
            err = f"OpenRouter API error: {json.dumps(result)}"
            st.error(err)
            return err
    except requests.exceptions.RequestException as e:
        err = f"Failed to connect to OpenRouter API: {str(e)}"
        st.error(err)
        return err
    except Exception as e:
        err = f"Failed to parse OpenRouter response: {str(e)}"
        st.error(err)
        return err

def display_chat_message(message, is_user=True):
    if is_user:
        st.markdown(f"""
        <div style='display: flex; justify-content: flex-end; margin: 8px 0;'>
            <div style='background: #3a86ff; color: #fff; padding: 12px 18px; border-radius: 18px 18px 4px 18px; max-width: 70%; box-shadow: 0 2px 8px rgba(58,134,255,0.08); font-size: 1.05rem;'>
                <span style='font-weight: 500;'>You</span><br>{message}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='display: flex; justify-content: flex-start; margin: 8px 0;'>
            <div style='background: #23272f; color: #e0e0e0; padding: 12px 18px; border-radius: 18px 18px 18px 4px; max-width: 70%; box-shadow: 0 2px 8px rgba(35,39,47,0.08); font-size: 1.05rem;'>
                <span style='font-weight: 500;'>Assistant</span><br>{message}
            </div>
        </div>
        """, unsafe_allow_html=True)

def get_embeddings():
    try:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
    except Exception as e:
        print(f"Error initializing embeddings: {e}")
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )

def main():
    init_session_state()
    if not st.session_state.user:
        st.title("Welcome to MindVault")
        tab1, tab2, tab3 = st.tabs(["Login", "Sign Up", "Guest Login"])
        with tab1:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Login")
                if submit:
                    if login_user(username, password):
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials")
        with tab2:
            with st.form("signup_form"):
                new_username = st.text_input("Choose Username")
                new_password = st.text_input("Choose Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                signup = st.form_submit_button("Sign Up")
                if signup:
                    success, message = register_user(new_username, new_password, confirm_password)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
        with tab3:
            if st.button("Continue as Guest"):
                guest_login()
                st.rerun()
    else:
        st.sidebar.title(f"Welcome, {st.session_state.user['username']}")
        st.sidebar.header("Subjects")
        with st.sidebar.form("add_subject"):
            new_subject = st.text_input("Add New Subject")
            if st.form_submit_button("Add"):
                success, message = add_subject(new_subject)
                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)
        subjects = get_user_subjects()
        for subject in subjects:
            col1, col2 = st.sidebar.columns([3, 1])
            with col1:
                if st.button(subject['name'], key=f"subject_{subject['_id']}"):
                    st.session_state.current_subject = subject
                    st.session_state.chat_history = get_chat_history(subject['_id'])
                    # Reset vector store, conversation context, and processed queries when switching subjects
                    st.session_state.vector_store = None
                    st.session_state.conversation_context = []
                    st.session_state.processed_queries = set()
                    st.session_state.current_audio_id = None
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"delete_{subject['_id']}"):
                    delete_subject(subject['_id'])
                    st.rerun()

        if st.session_state.current_subject:
            st.header(f"Chat about {st.session_state.current_subject['name']}")
            # display history
            for chat in st.session_state.chat_history:
                display_chat_message(chat['message'], True)
                display_chat_message(chat['response'], False)

            # PDF upload and processing (better handling & chunking)
            pdfs = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
            if pdfs:
                texts = []
                for pdf in pdfs:
                    pdf_reader = PdfReader(pdf)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            texts.append(page_text.strip())
                # split into smaller chunks for better RAG
                if texts:
                    splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
                    chunks = []
                    for t in texts:
                        chunks.extend(splitter.split_text(t))
                    # create embeddings and store to FAISS (in-memory vector store)
                    try:
                        embeddings = get_embeddings()
                        st.session_state.vector_store = FAISS.from_texts(chunks, embeddings)
                        st.success("Documents processed and stored.")
                        # Reset conversation context when new documents are uploaded
                        st.session_state.conversation_context = []
                    except Exception as e:
                        st.error(f"Error storing embeddings: {e}")
                        st.session_state.vector_store = None

            # Chat interface with text and voice input
            st.subheader("Ask questions about your PDFs")
            
            # Hide Streamlit audio input error messages and add auto-stop on silence
            st.markdown("""
            <style>
            /* Hide yellow error background in audio input */
            div[data-testid="stAudioInput"] div[style*="rgb(255, 243, 205)"] {
                display: none !important;
            }
            div[data-testid="stAudioInput"] div[style*="#fff3cd"] {
                display: none !important;
            }
            /* Hide error text elements */
            div[data-testid="stAudioInput"] span:has-text("error"),
            div[data-testid="stAudioInput"] p:has-text("error"),
            div[data-testid="stAudioInput"] div:has-text("error") {
                display: none !important;
            }
            </style>
            <script>
            // Hide error messages via JavaScript (runs after page load)
            function hideAudioErrors() {
                const audioInput = document.querySelector('[data-testid="stAudioInput"]');
                if (audioInput) {
                    // Find all elements with error text
                    const allElements = audioInput.querySelectorAll('*');
                    allElements.forEach(function(el) {
                        const text = el.textContent || el.innerText || '';
                        if (text.includes('An error has occurred') || 
                            text.includes('error') && text.includes('try again')) {
                            el.style.display = 'none';
                            el.style.visibility = 'hidden';
                            el.style.height = '0';
                            el.style.overflow = 'hidden';
                        }
                    });
                    // Also check for yellow background elements
                    const yellowElements = audioInput.querySelectorAll('div[style*="255, 243, 205"], div[style*="#fff3cd"]');
                    yellowElements.forEach(function(el) {
                        el.style.display = 'none';
                    });
                }
            }
            // Run immediately and on intervals
            hideAudioErrors();
            setInterval(hideAudioErrors, 500);
            // Also run when DOM changes
            const observer = new MutationObserver(hideAudioErrors);
            const audioContainer = document.querySelector('[data-testid="stAudioInput"]');
            if (audioContainer) {
                observer.observe(audioContainer, { childList: true, subtree: true });
            }
            
            // Auto-stop on silence detection
            (function() {
                let mediaRecorder = null;
                let audioChunks = [];
                let silenceTimer = null;
                let isRecording = false;
                const SILENCE_THRESHOLD = 0.01; // Adjust this value (0.01 = very sensitive, 0.1 = less sensitive)
                const SILENCE_DURATION = 1500; // Stop after 1.5 seconds of silence
                
                function setupAutoStop() {
                    // Find the audio input button/area
                    const audioInput = document.querySelector('[data-testid="stAudioInput"]');
                    if (!audioInput) return;
                    
                    // Try to access microphone when user clicks record
                    audioInput.addEventListener('click', function() {
                        if (!isRecording) {
                            startRecording();
                        }
                    });
                    
                    // Monitor for recording state changes
                    setInterval(function() {
                        const recordButton = audioInput.querySelector('button, [role="button"]');
                        if (recordButton && !isRecording) {
                            const buttonText = recordButton.textContent || '';
                            if (buttonText.includes('Record') || buttonText.includes('Start')) {
                                startRecording();
                            }
                        }
                    }, 500);
                }
                
                async function startRecording() {
                    try {
                        isRecording = true;
                        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                        mediaRecorder = new MediaRecorder(stream);
                        audioChunks = [];
                        
                        mediaRecorder.ondataavailable = function(event) {
                            if (event.data.size > 0) {
                                audioChunks.push(event.data);
                            }
                        };
                        
                        // Create audio context for silence detection
                        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
                        const analyser = audioContext.createAnalyser();
                        const microphone = audioContext.createMediaStreamSource(stream);
                        microphone.connect(analyser);
                        analyser.fftSize = 256;
                        const dataArray = new Uint8Array(analyser.frequencyBinCount);
                        
                        mediaRecorder.start();
                        
                        // Monitor audio levels for silence detection
                        function checkSilence() {
                            if (!isRecording) return;
                            
                            analyser.getByteFrequencyData(dataArray);
                            const average = dataArray.reduce((a, b) => a + b) / dataArray.length;
                            const normalized = average / 255;
                            
                            if (normalized < SILENCE_THRESHOLD) {
                                // Silence detected
                                if (!silenceTimer) {
                                    silenceTimer = setTimeout(function() {
                                        // Stop recording after silence duration
                                        stopRecording();
                                    }, SILENCE_DURATION);
                                }
                            } else {
                                // Sound detected, clear silence timer
                                if (silenceTimer) {
                                    clearTimeout(silenceTimer);
                                    silenceTimer = null;
                                }
                            }
                            
                            if (isRecording) {
                                requestAnimationFrame(checkSilence);
                            }
                        }
                        
                        checkSilence();
                        
                    } catch (err) {
                        console.log('Auto-stop recording setup:', err);
                        isRecording = false;
                    }
                }
                
                function stopRecording() {
                    if (!isRecording || !mediaRecorder) return;
                    
                    isRecording = false;
                    if (silenceTimer) {
                        clearTimeout(silenceTimer);
                        silenceTimer = null;
                    }
                    
                    if (mediaRecorder.state !== 'inactive') {
                        mediaRecorder.stop();
                    }
                    
                    // Stop all tracks
                    if (mediaRecorder.stream) {
                        mediaRecorder.stream.getTracks().forEach(track => track.stop());
                    }
                    
                    // Try to trigger Streamlit's stop button
                    setTimeout(function() {
                        const audioInput = document.querySelector('[data-testid="stAudioInput"]');
                        if (audioInput) {
                            const stopButton = audioInput.querySelector('button');
                            if (stopButton) {
                                stopButton.click();
                            }
                        }
                    }, 100);
                }
                
                // Initialize when page loads
                setTimeout(setupAutoStop, 1000);
            })();
            </script>
            """, unsafe_allow_html=True)
            
            # Text input - use form for proper submission
            with st.form("text_query_form", clear_on_submit=False):
                text_query = st.text_input("Type your question", key="text_query_input", placeholder="Type your question and press Enter, or use microphone below")
                text_submitted = st.form_submit_button("Send", use_container_width=True)
            
            # Voice input using microphone
            audio_bytes = st.audio_input("Or speak your question", key="audio_input")
            
            # Show friendly message after successful recognition
            if st.session_state.current_audio_id:
                st.info("💡 You can ask your next question using text or microphone")
            
            # Determine which query to use
            query = None
            is_voice_query = False
            
            # Process voice input if provided
            if audio_bytes is not None:
                # Get a unique identifier for this audio (using file size and timestamp)
                try:
                    # Create a copy of audio data to avoid issues with file pointer
                    audio_bytes.seek(0)
                    audio_data = audio_bytes.read()
                    audio_id = f"{len(audio_data)}_{hash(audio_data)}"
                    
                    # Only process if this is a new audio input
                    if audio_id != st.session_state.current_audio_id:
                        # Create a new file-like object from the audio data
                        audio_file_copy = BytesIO(audio_data)
                        
                        with st.spinner("Converting speech to text..."):
                            voice_query = speech_to_text(audio_file_copy)
                        if voice_query:
                            st.success(f"🎤 Recognized: **{voice_query}**")
                            query = voice_query
                            is_voice_query = True
                            st.session_state.current_audio_id = audio_id
                            st.session_state.last_text_query = None  # Reset text tracking
                except Exception:
                    # Silently handle any errors - don't show error message
                    pass
            elif text_submitted and text_query and text_query.strip():
                # Use text query if submitted via form and it's different from last one
                text_query_clean = text_query.strip()
                if text_query_clean != st.session_state.last_text_query:
                    query = text_query_clean
                    st.session_state.current_audio_id = None  # Reset audio tracking
                    st.session_state.last_text_query = text_query_clean
            
            # Process query from either text or voice (only if not already processed)
            if query and query not in st.session_state.processed_queries:
                display_chat_message(query, True)
                try:
                    has_context = False
                    context = ""
                    
                    if st.session_state.vector_store:
                        # Retrieve relevant chunks from PDFs
                        results = st.session_state.vector_store.similarity_search(query=query, k=5)
                        if results:
                            context_chunks = [r.page_content for r in results if getattr(r, 'page_content', None)]
                            if context_chunks:
                                context = "\n\n".join([f"Document excerpt {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
                                has_context = True
                                prompt = (
                                    f"Based ONLY on the following context from the uploaded PDF documents, answer the question.\n\n"
                                    f"Document Context:\n{context}\n\n"
                                    f"Question: {query}\n\n"
                                    f"Important: Answer strictly based on the document context above. If the answer is not in the context, say 'This information is not available in the uploaded document.'"
                                )
                            else:
                                prompt = query
                        else:
                            prompt = query
                    else:
                        # No documents uploaded
                        prompt = query
                        response = "Please upload PDF documents first to ask questions about them."
                        display_chat_message(response, False)
                        save_chat_message(st.session_state.current_subject['_id'], query, response)
                        st.session_state.chat_history = get_chat_history(st.session_state.current_subject['_id'])
                        # Add to conversation context
                        st.session_state.conversation_context.append({
                            'question': query,
                            'answer': response
                        })
                        # Mark query as processed
                        st.session_state.processed_queries.add(query)
                        st.rerun()
                        return
                    
                    # Get response from AI
                    with st.spinner("Thinking..."):
                        response = get_openrouter_response(prompt, st.session_state.current_subject['name'], has_context=has_context)
                    
                    display_chat_message(response, False)
                    save_chat_message(st.session_state.current_subject['_id'], query, response)
                    st.session_state.chat_history = get_chat_history(st.session_state.current_subject['_id'])
                    
                    # Add to conversation context for follow-up questions
                    st.session_state.conversation_context.append({
                        'question': query,
                        'answer': response
                    })
                    
                    # Keep only last 10 exchanges to avoid token limits
                    if len(st.session_state.conversation_context) > 10:
                        st.session_state.conversation_context = st.session_state.conversation_context[-10:]
                    
                    # Mark query as processed to prevent reprocessing
                    st.session_state.processed_queries.add(query)
                    
                    # Limit processed queries set size to avoid memory issues
                    if len(st.session_state.processed_queries) > 50:
                        # Clear half of the set (sets are unordered, so we just clear some)
                        queries_list = list(st.session_state.processed_queries)
                        st.session_state.processed_queries = set(queries_list[len(queries_list)//2:])
                    
                    st.rerun()
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")

        if st.sidebar.button("Logout"):
            st.session_state.user = None
            st.session_state.current_subject = None
            st.session_state.chat_history = []
            st.rerun()

if __name__ == '__main__':
    main()
