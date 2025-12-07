import streamlit as st
import torch
import os
from src.model import CharLSTM
from src.utils import load_vocab, encode, decode, sample_next_token
from src.config import LMConfig

st.set_page_config(page_title="LSTM Text Generator", page_icon="🤖", layout="wide")

# Title and Description
st.title("🤖 LSTM Text Generation")
st.markdown("""
This app generates text using a character-level LSTM model trained on *Candide* (Voltaire).
Adjust the parameters in the sidebar and click **Generate**!
""")

# Sidebar Parameters
st.sidebar.header("Parameters")
model_option = st.sidebar.selectbox("Select Model", ["Character Level", "Word Level"])
temperature = st.sidebar.slider("Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1, help="Higher values = more random/creative. Lower values = more predictable.")
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=1000, value=400, step=50)
top_k = st.sidebar.slider("Top-K Sampling", min_value=0, max_value=50, value=0, help="Limit sampling to top K probabilities. 0 to disable.")

# Determine files based on selection
if model_option == "Character Level":
    model_file = "model.pth"
    vocab_file = "vocab.json"
else:
    model_file = "model_w.pth"
    vocab_file = "vocab_w.json"

# Load Resources (Cached)
@st.cache_resource
def load_resources(model_filename, vocab_filename):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, 'checkpoints', model_filename)
    vocab_path = os.path.join(base_dir, 'checkpoints', vocab_filename)
    
    if not os.path.exists(ckpt_path) or not os.path.exists(vocab_path):
        st.error(f"Checkpoint or Vocab not found: {ckpt_path} or {vocab_path}")
        return None, None, None, None, None

    # Load Vocab
    stoi, itos = load_vocab(vocab_path)
    vocab_size = len(stoi)
    
    # Load Model
    ckpt = torch.load(ckpt_path, map_location=device)
    net_cfg = ckpt['config']
    
    # Detect model type (char or word)
    model_type = net_cfg.get('level', 'char')  # Default to char for backward compatibility
    
    model = CharLSTM(
        vocab_size=net_cfg['vocab_size'],
        emb_dim=net_cfg['emb_dim'],
        hidden_dim=net_cfg['hidden_dim'],
        num_layers=net_cfg['num_layers'],
        dropout=net_cfg['dropout']
    ).to(device)
    
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    return model, stoi, itos, device, model_type

model, stoi, itos, device, model_type = load_resources(model_file, vocab_file)


col1, col2 = st.columns([1, 2])
import time 



col1, col2 = st.columns([1, 2], gap="medium")

with col1:
    st.subheader("Input")
    prompt = st.text_area("Enter a prompt:", value="Hello, Are you ", height=150, help="The starting text for the AI.")
    
    generate_btn = st.button("✨ Generate Text", type="primary", use_container_width=True)

with col2:
    st.subheader("Generated Output")
    
    output_container = st.container(border=True)
    
    with output_container:
        output_placeholder = st.empty()
        
    metrics_placeholder = st.empty()
    metrics_placeholder = st.empty()

if generate_btn and model:
    if not prompt:
        st.warning("⚠️ Please enter a prompt to start.")
    else:
        def format_output(prompt_text, gen_text):
            return f"""
            <div style="font-family: sans-serif; line-height: 1.6; font-size: 1.1rem;">
                <span style="color: #6c757d; font-weight: bold;">{prompt_text}</span>
                <span style="color: #007bff; background-color: rgba(0, 123, 255, 0.1); padding: 0 4px; border-radius: 4px;">
                    {gen_text}
                </span>
            </div>
            """

        with st.spinner("🧠 Dreaming up text..."):
            start_time = time.time()
            
            if model_type == "word":
                from src.utils import tokenize_words
                prompt_tokens = tokenize_words(prompt)
                input_ids = [stoi.get(w, 0) for w in prompt_tokens]
                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
                
                hidden = None
                generated_part_list = [] # List to hold only the new words
                
                with torch.no_grad():
                    logits, hidden = model(input_tensor, hidden)
                    last_token = input_tensor[0, -1]
                    
                    output_placeholder.markdown(format_output(prompt, ""), unsafe_allow_html=True)
                    
                    for i in range(max_tokens):
                        x = last_token.view(1, 1)
                        logits, hidden = model(x, hidden)
                        next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k if top_k > 0 else None)
                        
                        word = itos.get(next_id, "<UNK>")
                        generated_part_list.append(word)
                        last_token = torch.tensor(next_id, device=device)
                        
                        # Update UI every 5 tokens for speed, or every token for smoothness
                        if i % 2 == 0:
                            gen_text_str = " ".join(generated_part_list)
                            output_placeholder.markdown(format_output(prompt, " " + gen_text_str), unsafe_allow_html=True)
                    
                    final_gen_text = " " + " ".join(generated_part_list)
                    full_text = prompt + final_gen_text

            else:
                # Character-level generation
                input_ids = torch.tensor([encode(prompt, stoi)], dtype=torch.long, device=device)
                hidden = None
                generated_part_str = ""
                
                with torch.no_grad():
                    logits, hidden = model(input_ids, hidden)
                    last_token_id = input_ids[0, -1]
                    
                    output_placeholder.markdown(format_output(prompt, ""), unsafe_allow_html=True)
                    
                    for i in range(max_tokens):
                        x = last_token_id.view(1, 1)
                        logits, hidden = model(x, hidden)
                        next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k if top_k > 0 else None)
                        
                        char = itos[next_id]
                        generated_part_str += char
                        last_token_id = torch.tensor(next_id, device=device)
                        
                        if i % 5 == 0:
                            output_placeholder.markdown(format_output(prompt, generated_part_str), unsafe_allow_html=True)
                    
                    final_gen_text = generated_part_str
                    full_text = prompt + final_gen_text
            
            # --- Final Update ---
            output_placeholder.markdown(format_output(prompt, final_gen_text), unsafe_allow_html=True)
            
            # --- Metrics & Utilities ---
            end_time = time.time()
            duration = end_time - start_time
            tokens_per_sec = max_tokens / duration

            with metrics_placeholder.container():
                st.markdown("---")
                m1, m2, m3 = st.columns(3)
                m1.metric("Time Taken", f"{duration:.2f}s")
                m2.metric("Tokens Generated", max_tokens)
                m3.metric("Speed", f"{tokens_per_sec:.2f} tok/s")
                
                st.download_button(
                    label="📥 Download Text",
                    data=full_text,
                    file_name="generated_text.txt",
                    mime="text/plain",
                    use_container_width=True
                )

st.markdown("---")
st.caption("Built with Moahamed Ouaddane ")


