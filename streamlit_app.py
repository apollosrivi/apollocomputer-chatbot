import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="Apollo Computer Education Center Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .chat-message {
        margin-bottom: 1.5rem;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        margin-left: 2rem;
    }
    .bot-message {
        background-color: #f5f5f5;
        margin-right: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🎓 Apollo Computer Education Center Chatbot")
st.markdown("Your intelligent assistant for courses, schedules, resources, and academic support")

# Initialize session state
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key")
    
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    
    temperature = st.slider("Model Temperature", 0.0, 1.0, 0.7, help="Lower = more focused, Higher = more creative")
    
    st.divider()
    
    st.header("📚 Knowledge Base")
    
    # Load documents
    if st.button("Load Documents from PDF Folder", key="load_docs"):
        with st.spinner("Loading documents..."):
            try:
                # Load PDFs from 'documents' folder
                loader = DirectoryLoader(
                    "./documents",
                    glob="**/*.pdf",
                    loader_cls=PyPDFLoader
                )
                documents = loader.load()
                
                if documents:
                    # Split text into chunks
                    text_splitter = CharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )
                    docs = text_splitter.split_documents(documents)
                    
                    # Create embeddings and vector store
                    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                    st.session_state.knowledge_base = FAISS.from_documents(docs, embeddings)
                    
                    # Create QA chain
                    custom_prompt = PromptTemplate(
                        input_variables=["context", "question"],
                        template="""You are an intelligent education center assistant. 
                        Use the provided context to answer questions about courses, schedules, materials, and student support.
                        
                        Context: {context}
                        
                        Question: {question}
                        
                        Provide helpful, accurate, and friendly responses."""
                    )
                    
                    llm = OpenAI(temperature=temperature, openai_api_key=api_key)
                    st.session_state.qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=st.session_state.knowledge_base.as_retriever(),
                        chain_type_kwargs={"prompt": custom_prompt}
                    )
                    
                    st.success(f"✅ Loaded {len(documents)} documents with {len(docs)} chunks!")
                else:
                    st.warning("No PDF files found in ./documents folder")
            except Exception as e:
                st.error(f"Error loading documents: {e}")
    
    st.divider()
    
    # Clear chat history
    if st.button("Clear Chat History", key="clear_chat"):
        st.session_state.conversation_history = []
        st.success("Chat history cleared!")

# Main chat interface
if not api_key:
    st.warning("⚠️ Please enter your OpenAI API Key in the sidebar to get started.")
else:
    # Display conversation history
    for message in st.session_state.conversation_history:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="chat-message user-message">
                <b>You:</b> {message["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-message bot-message">
                <b>Apollo Chatbot:</b> {message["content"]}
            </div>
            """, unsafe_allow_html=True)
    
    # Input area
    st.divider()
    
    # User input
    user_input = st.text_input(
        "Ask me anything about Apollo Computer Education Center:",
        placeholder="e.g., What courses do you offer? How do I register for classes?"
    )
    
    if user_input:
        with st.spinner("Thinking..."):
            try:
                # Add user message to history
                st.session_state.conversation_history.append({
                    "role": "user",
                    "content": user_input
                })
                
                # Get response from QA chain if knowledge base exists
                if st.session_state.qa_chain:
                    response = st.session_state.qa_chain.run(user_input)
                else:
                    # Fallback to direct LLM response if no knowledge base loaded
                    from langchain_openai import OpenAI
                    llm = OpenAI(temperature=temperature, openai_api_key=api_key)
                    response = llm.predict(text=user_input)
                
                # Add bot response to history
                st.session_state.conversation_history.append({
                    "role": "assistant",
                    "content": response
                })
                
                # Rerun to display new messages
                st.rerun()
            
            except Exception as e:
                st.error(f"Error generating response: {e}")

# Footer
st.divider()
st.markdown("""
---
**Apollo Computer Education Center Chatbot** | Powered by OpenAI GPT | Built with Streamlit & LangChain
""")
