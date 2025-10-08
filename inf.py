# app.py
import streamlit as st
import yfinance as yf
from transformers import pipeline
import re
# pip install streamlit yfinance transformers torch

st.set_page_config(page_title="Free Stock Chat AI", page_icon="💹")

st.title("💹 Free Stock Chat AI")

# Sidebar to select model
st.sidebar.header("Select AI Model")
model_name = st.sidebar.selectbox(
    "Choose a text-generation model",
    ("distilbert/distilgpt2", "gpt2", "gpt2-medium")
)

st.sidebar.info("💡 Tip: Ask about stock prices, market cap, or general info. Example: 'What's the price of AAPL?'")

# Load model
@st.cache_resource(show_spinner=True)
def load_model(model_name):
    return pipeline("text-generation", model=model_name)

pipe = load_model(model_name)

# Improved ticker detection
def extract_ticker(text):
    """Extract potential stock ticker from text"""
    # Common patterns: uppercase 1-5 letters, possibly with $
    patterns = [
        r'\$([A-Z]{1,5})\b',  # $AAPL
        r'\b([A-Z]{1,5})\b'    # AAPL
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text.upper())
        if matches:
            # Return first match that looks like a valid ticker
            for match in matches:
                if len(match) >= 1 and len(match) <= 5:
                    return match
    return None

# Fetch stock information
def get_stock_info(ticker):
    """Fetch stock data from yfinance"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # Get current price
        current_price = info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose')
        
        # Format market cap
        market_cap = info.get('marketCap')
        if market_cap:
            if market_cap >= 1e12:
                market_cap_str = f"${market_cap/1e12:.2f}T"
            elif market_cap >= 1e9:
                market_cap_str = f"${market_cap/1e9:.2f}B"
            elif market_cap >= 1e6:
                market_cap_str = f"${market_cap/1e6:.2f}M"
            else:
                market_cap_str = f"${market_cap:,.0f}"
        else:
            market_cap_str = "N/A"
        
        company_name = info.get('longName', ticker)
        
        return {
            'success': True,
            'ticker': ticker,
            'name': company_name,
            'price': current_price,
            'market_cap': market_cap_str,
            'summary': f"**{company_name} ({ticker})**\n- Current Price: ${current_price:.2f}\n- Market Cap: {market_cap_str}"
        }
    except Exception as e:
        return {
            'success': False,
            'ticker': ticker,
            'error': str(e)
        }

# Initialize chat history
if "history" not in st.session_state:
    st.session_state.history = []

# Chat input
user_input = st.chat_input("Ask about any stock (e.g., AAPL, TSLA, MSFT):")

if user_input:
    # Extract ticker
    ticker = extract_ticker(user_input)
    
    # Fetch stock info if ticker found
    stock_data = None
    stock_summary = ""
    
    if ticker:
        stock_data = get_stock_info(ticker)
        if stock_data['success']:
            stock_summary = stock_data['summary']
        else:
            stock_summary = f"⚠️ Could not fetch data for {ticker}. Please verify the ticker symbol."
    
    # Prepare AI prompt - keep it short for better results
    if stock_data and stock_data['success']:
        prompt = f"Question: {user_input}\nStock: {ticker} is ${stock_data['price']:.2f}, Market Cap {stock_data['market_cap']}\nAnswer:"
    else:
        prompt = f"Question: {user_input}\nAnswer as a financial assistant:"
    
    # Generate response
    try:
        result = pipe(prompt, max_new_tokens=100, do_sample=True, temperature=0.7, pad_token_id=50256)[0]["generated_text"]
        
        # Extract only the new generated text (remove the prompt)
        ai_response = result[len(prompt):].strip()
        
        # If response is too short or empty, provide stock info directly
        if len(ai_response) < 10 and stock_summary:
            ai_response = stock_summary
        elif stock_summary and ticker:
            # Prepend stock info to AI response
            ai_response = f"{stock_summary}\n\n{ai_response}"
        
    except Exception as e:
        ai_response = f"⚠️ Error generating response: {str(e)}\n\n{stock_summary if stock_summary else 'Please try again.'}"
    
    # Save to history
    st.session_state.history.append(("user", user_input))
    st.session_state.history.append(("assistant", ai_response))

# Display chat history
for sender, msg in st.session_state.history:
    with st.chat_message(sender):
        st.write(msg)

# Clear chat button
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.history = []
    st.rerun()
    